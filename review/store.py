"""SQLite-backed queue, annotation storage, and inter-annotator agreement.

Two databases, deliberately separate:
  predicted.sqlite    read-only, built offline by build_cache.py from
                       SurrealDB + the local transcripts. Baked into the
                       Docker image.
  annotations.sqlite   mutable, one row per (sentence, annotator). Lives on a
                       persistent volume so redeploying the image never
                       touches it.
"""
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from itertools import combinations

import config


def _connect(path, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_annotations_db() -> None:
    conn = _connect(config.ANNOTATIONS_DB)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS annotations (
            sentence_id TEXT NOT NULL,
            annotator TEXT NOT NULL,
            groups_json TEXT NOT NULL,
            no_negation INTEGER NOT NULL DEFAULT 0,
            garbled INTEGER NOT NULL DEFAULT 0,
            note TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL,
            PRIMARY KEY (sentence_id, annotator)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS transcripts (
            doc_id TEXT NOT NULL,
            annotator TEXT NOT NULL,
            lines_json TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT '',
            done INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (doc_id, annotator)
        )
        """
    )
    conn.execute("PRAGMA journal_mode=WAL")
    conn.commit()
    conn.close()


def assigned_annotators(sentence_id: str, overlap: int, roster=None) -> list[str]:
    """Deterministic coverage — a pure function of the id, so no assignment
    table is needed and nothing drifts across restarts. Adding/removing an
    annotator reshuffles who's excluded on not-yet-submitted items only."""
    roster = roster or config.ANNOTATORS
    if not roster:
        return []
    overlap = min(overlap, len(roster))
    start = int(hashlib.sha256(sentence_id.encode()).hexdigest(), 16) % len(roster)
    return [roster[(start + i) % len(roster)] for i in range(overlap)]


# For sentences (unlike documents), every one of the 3 pairs {A,B},{B,C},{C,A}
# must get an exactly-even share, not just a hash-balanced approximation —
# so this cycles through them by position (`sent_idx`) rather than hashing
# the id. Still a pure function, no assignment table.
_SENTENCE_PAIRS = [(0, 1), (1, 2), (2, 0)]


def sentence_pair(sent_idx: int, roster=None) -> list[str]:
    roster = roster or config.NEGATION_ANNOTATORS
    if len(roster) != 3:
        # The even 3-way pairing only makes sense for exactly 3 annotators;
        # fall back to the general hash-balanced coverage otherwise.
        return assigned_annotators(str(sent_idx), roster=roster, overlap=min(2, len(roster)))
    a, b = _SENTENCE_PAIRS[sent_idx % 3]
    return [roster[a], roster[b]]


def all_sentences() -> list[sqlite3.Row]:
    conn = _connect(config.PREDICTED_DB, readonly=True)
    rows = conn.execute("SELECT * FROM sentences ORDER BY sent_idx").fetchall()
    conn.close()
    return rows


def get_sentence(sentence_id: str):
    conn = _connect(config.PREDICTED_DB, readonly=True)
    row = conn.execute("SELECT * FROM sentences WHERE id = ?", (sentence_id,)).fetchone()
    conn.close()
    return row


def existing_submissions(annotator: str) -> set[str]:
    conn = _connect(config.ANNOTATIONS_DB)
    rows = conn.execute(
        "SELECT sentence_id FROM annotations WHERE annotator = ?", (annotator,)
    ).fetchall()
    conn.close()
    return {r["sentence_id"] for r in rows}


def queue_for(annotator: str, skip: set[str] = frozenset()) -> list[sqlite3.Row]:
    done = existing_submissions(annotator)
    return [
        row
        for row in all_sentences()
        if annotator in sentence_pair(row["sent_idx"])
        and row["id"] not in done
        and row["id"] not in skip
    ]


def get_submission(sentence_id: str, annotator: str):
    conn = _connect(config.ANNOTATIONS_DB)
    row = conn.execute(
        "SELECT * FROM annotations WHERE sentence_id = ? AND annotator = ?",
        (sentence_id, annotator),
    ).fetchone()
    conn.close()
    return row


def save_annotation(sentence_id, annotator, groups, no_negation, garbled, note) -> None:
    conn = _connect(config.ANNOTATIONS_DB)
    conn.execute(
        """
        INSERT INTO annotations
            (sentence_id, annotator, groups_json, no_negation, garbled, note, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (sentence_id, annotator) DO UPDATE SET
            groups_json = excluded.groups_json,
            no_negation = excluded.no_negation,
            garbled = excluded.garbled,
            note = excluded.note,
            updated_at = excluded.updated_at
        """,
        (
            sentence_id, annotator, json.dumps(groups), int(no_negation), int(garbled),
            note, datetime.now(timezone.utc).isoformat(),
        ),
    )
    conn.commit()
    conn.close()


# ---------- transcript-correction track (one document = one full audio file) ----------

def all_documents() -> list[sqlite3.Row]:
    conn = _connect(config.PREDICTED_DB, readonly=True)
    rows = conn.execute("SELECT * FROM documents ORDER BY eid, role").fetchall()
    conn.close()
    return [r for r in rows if r["eid"] not in config.EXCLUDED_DOCUMENT_EIDS]


def get_document(doc_id: str):
    conn = _connect(config.PREDICTED_DB, readonly=True)
    row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    conn.close()
    return row


def _balanced_transcript_assignment(roster=None, documents=None) -> dict[str, str]:
    """doc_id -> annotator, balanced by total WORD COUNT rather than by
    document count. Documents vary wildly in length, so a hash-balanced (or
    even a document-count-balanced) split can leave one annotator with far
    more actual transcript to review than another.

    Greedy longest-processing-time bin-balancing: hand out documents
    largest-first, each to whichever annotator currently has the fewest
    words assigned so far. Deterministic given the document set and roster
    (word count and doc id are the only tie-breakers) — still no assignment
    table, just no longer decomposable into a per-document hash, since
    balancing needs the whole set at once. Cheap enough to recompute on
    every call for a corpus this size (tens of documents).
    """
    roster = roster or config.TRANSCRIPT_ANNOTATORS
    if not roster:
        return {}
    documents = all_documents() if documents is None else documents
    docs = [(d["id"], len(json.loads(d["words_json"]))) for d in documents]
    docs.sort(key=lambda d: (-d[1], d[0]))  # largest first; doc id breaks ties

    load = {name: 0 for name in roster}
    assignment = {}
    for doc_id, n_words in docs:
        annotator = min(roster, key=lambda name: (load[name], roster.index(name)))
        assignment[doc_id] = annotator
        load[annotator] += n_words
    return assignment


def assigned_annotator_for_document(doc_id: str, roster=None) -> str | None:
    """Exactly one annotator per document — unlike sentences, these aren't
    double-covered."""
    return _balanced_transcript_assignment(roster).get(doc_id)


def get_transcript_submission(doc_id: str, annotator: str):
    conn = _connect(config.ANNOTATIONS_DB)
    row = conn.execute(
        "SELECT * FROM transcripts WHERE doc_id = ? AND annotator = ?", (doc_id, annotator)
    ).fetchone()
    conn.close()
    return row


def save_transcript(doc_id: str, annotator: str, lines: list, note: str, done: bool) -> None:
    conn = _connect(config.ANNOTATIONS_DB)
    conn.execute(
        """
        INSERT INTO transcripts (doc_id, annotator, lines_json, note, done, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT (doc_id, annotator) DO UPDATE SET
            lines_json = excluded.lines_json,
            note = excluded.note,
            done = excluded.done,
            updated_at = excluded.updated_at
        """,
        (doc_id, annotator, json.dumps(lines), note, int(done), datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    conn.close()


def documents_for(annotator: str) -> list[dict]:
    """Every document assigned to this annotator, with their status on it."""
    assignment = _balanced_transcript_assignment()
    out = []
    for row in all_documents():
        if assignment.get(row["id"]) != annotator:
            continue
        sub = get_transcript_submission(row["id"], annotator)
        status = "not started" if sub is None else ("done" if sub["done"] else "in progress")
        n_words = len(json.loads(row["words_json"]))
        out.append({
            "id": row["id"], "eid": row["eid"], "role": row["role"],
            "n_words": n_words, "status": status,
        })
    return out


def transcript_progress_summary() -> dict[str, dict]:
    docs = all_documents()
    assignment = _balanced_transcript_assignment()
    conn = _connect(config.ANNOTATIONS_DB)
    done_by = {
        r["annotator"]: r["n"]
        for r in conn.execute(
            "SELECT annotator, COUNT(*) AS n FROM transcripts WHERE done = 1 GROUP BY annotator"
        )
    }
    conn.close()
    out = {}
    for name in config.TRANSCRIPT_ANNOTATORS:
        mine = [d for d in docs if assignment.get(d["id"]) == name]
        assigned_words = sum(len(json.loads(d["words_json"])) for d in mine)
        out[name] = {"assigned": len(mine), "assigned_words": assigned_words, "done": done_by.get(name, 0)}
    return out


def progress_summary() -> dict[str, dict]:
    sentences = all_sentences()
    conn = _connect(config.ANNOTATIONS_DB)
    done_by = {
        r["annotator"]: r["n"]
        for r in conn.execute("SELECT annotator, COUNT(*) AS n FROM annotations GROUP BY annotator")
    }
    conn.close()
    out = {}
    for name in config.NEGATION_ANNOTATORS:
        assigned = sum(1 for s in sentences if name in sentence_pair(s["sent_idx"]))
        out[name] = {"assigned": assigned, "done": done_by.get(name, 0)}
    return out


def _word_labels(sentence_row, groups_json: str, field: str) -> dict[int, int]:
    """word-index -> 0/1 for whether it's in `field` ('cue'/'scope') of any group,
    whole-word or sub-word alike (agreement is measured per word, not per character)."""
    labels = {i: 0 for i in range(sentence_row["word_start"], sentence_row["word_end"])}
    for g in json.loads(groups_json):
        for entry in g.get(field, []):
            i = entry["i"] if isinstance(entry, dict) else entry
            if i in labels:
                labels[i] = 1
    return labels


def cohen_kappa(pairs: list[tuple[int, int]]):
    n = len(pairs)
    if n == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    a_pos = sum(a for a, _ in pairs) / n
    b_pos = sum(b for _, b in pairs) / n
    pe = a_pos * b_pos + (1 - a_pos) * (1 - b_pos)
    if pe >= 1:
        return 1.0 if po == 1 else 0.0
    return (po - pe) / (1 - pe)


def pairwise_agreement() -> list[dict]:
    """Cohen's kappa on cue/scope word-presence, pooled over every sentence
    both annotators of a pair submitted. Small corpus — recomputed fresh on
    each call rather than cached."""
    sentences = {s["id"]: s for s in all_sentences()}
    conn = _connect(config.ANNOTATIONS_DB)
    subs: dict[str, dict[str, str]] = {}
    for r in conn.execute("SELECT sentence_id, annotator, groups_json FROM annotations"):
        subs.setdefault(r["sentence_id"], {})[r["annotator"]] = r["groups_json"]
    conn.close()

    results = []
    for a, b in combinations(sorted(config.NEGATION_ANNOTATORS), 2):
        cue_pairs, scope_pairs, shared = [], [], 0
        for sid, by_annotator in subs.items():
            if a not in by_annotator or b not in by_annotator or sid not in sentences:
                continue
            shared += 1
            srow = sentences[sid]
            a_cue = _word_labels(srow, by_annotator[a], "cue")
            b_cue = _word_labels(srow, by_annotator[b], "cue")
            a_scope = _word_labels(srow, by_annotator[a], "scope")
            b_scope = _word_labels(srow, by_annotator[b], "scope")
            for i in a_cue:
                cue_pairs.append((a_cue[i], b_cue[i]))
                scope_pairs.append((a_scope[i], b_scope[i]))
        results.append(
            {
                "pair": f"{a} / {b}",
                "shared_sentences": shared,
                "cue_kappa": cohen_kappa(cue_pairs),
                "scope_kappa": cohen_kappa(scope_pairs),
            }
        )
    return results


def demo():
    roster = ["Alice", "Bob", "Carol"]

    pair_counts = {}
    member_counts = {n: 0 for n in roster}
    for i in range(2000):
        pair = tuple(sentence_pair(i, roster=roster))
        assert len(pair) == 2 and pair[0] != pair[1]
        pair_counts[pair] = pair_counts.get(pair, 0) + 1
        for n in pair:
            member_counts[n] += 1
    assert set(pair_counts) == {("Alice", "Bob"), ("Bob", "Carol"), ("Carol", "Alice")}
    assert sorted(pair_counts.values()) == [666, 667, 667]  # exact 3-way split of 2000
    assert all(c == 4000 // 3 or c == 4000 // 3 + 1 for c in member_counts.values()), member_counts

    assert cohen_kappa([(1, 1), (0, 0), (1, 1), (0, 0)]) == 1.0
    assert cohen_kappa([(1, 0), (0, 1)]) == -1.0
    assert cohen_kappa([]) is None

    doc_counts = {n: 0 for n in roster}
    for i in range(60):
        picked = assigned_annotators(f"doc-{i}", roster=roster, overlap=1)
        assert len(picked) == 1, picked
        doc_counts[picked[0]] += 1
    assert all(c > 0 for c in doc_counts.values()), doc_counts  # each annotator gets some

    # _balanced_transcript_assignment: wildly uneven document sizes should
    # still balance out close to evenly by total word count, not just by
    # document count.
    fake_docs = [{"id": f"d{i}", "words_json": json.dumps(list(range(n)))}
                 for i, n in enumerate([500, 50, 40, 30, 20, 10, 5, 5, 5, 5, 5, 5])]
    assignment = _balanced_transcript_assignment(roster=roster, documents=fake_docs)
    assert set(assignment) == {d["id"] for d in fake_docs}  # every doc assigned, exactly once
    loads = {n: 0 for n in roster}
    for d in fake_docs:
        loads[assignment[d["id"]]] += len(json.loads(d["words_json"]))
    assert max(loads.values()) - min(loads.values()) <= 500, loads  # bounded by the largest doc

    print("ok:", pair_counts, doc_counts, loads)


if __name__ == "__main__":
    demo()

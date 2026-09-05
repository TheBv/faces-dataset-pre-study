"""Offline: transform submitted review-app sentence annotations into the same
shape the old D-NEG pipeline wrote to SurrealDB's `negation` table — a list of
records with `cue_tokens`/`scope_tokens` arrays of real `Word` record IDs (see
VR_NEG_FACES/src/main_utils/negation_annotation.py's `upload_negations`). That
shape is what VR_NEG_FACES/src/main_utils/dataset_creation.py's
`select_words`/`select_contexts` consume to pull VR motion-capture windows
around each labeled word, so this is the join point that lets the new
annotations feed the exact same downstream training pipeline the D-NEG labels
did.

Sub-word cue/scope spans collapse to whole-word membership: the old schema
only ever referenced whole Word records, so a partial mark on a word (e.g.
just the "un-" prefix) counts as marking the whole word — the same collapse
`store._word_labels` already does for inter-annotator kappa.

Each sentence's `item_uuid` is blinded (no interview/word ids) in the sample
the review app actually annotates from, so this re-resolves the words by:
  1. joining `item_uuid` back through the *unblinded* master sample
     (`../data/neg_samples/neg_anno_sample.csv`) to get (interview_id, role);
  2. fetching that (experiment, role)'s full `Word` list from SurrealDB and
     rebuilding the same space-joined text `create_neg_anno_sample.py` sentence-
     split from (`" ".join(word.text for word in ...)`);
  3. locating the sentence's `text` as a substring of that joined text — since
     spaCy sentence spans are character slices of their input, this substring
     is exactly the run of original words, in order, with no retokenization
     drift. A sentence text that isn't a *unique* substring (the phrase
     recurs verbatim elsewhere in the same interview/role) is reported and
     skipped rather than guessed at.

    python neo/negation/faces-dataset-pre-study/review/export_to_negation_mapping.py \
        [--annotations path/to/annotations.sqlite] [--out negation_mapping.json]

Needs SurrealDB credentials (neo/config.py). Doesn't run inside the hosted
container — this is an analysis/export step, run locally against a copy of
(or the live) annotations.sqlite.
"""
import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

REVIEW_DIR = Path(__file__).resolve().parent
SUBMODULE_ROOT = REVIEW_DIR.parent
REPO_ROOT = REVIEW_DIR.parents[3]
sys.path.insert(0, str(REPO_ROOT))

from surrealdb import RecordID, Surreal  # noqa: E402

import config  # noqa: E402
from neo import config as neo_config  # noqa: E402

MASTER_SAMPLE_CSV = SUBMODULE_ROOT / "data" / "neg_samples" / "neg_anno_sample.csv"


def connect():
    db = Surreal(neo_config.SURREAL_URL)
    db.signin({
        "username": neo_config.SURREAL_USER,
        "password": neo_config.SURREAL_PASS,
        "namespace": neo_config.SURREAL_NS,
    })
    db.use(neo_config.SURREAL_NS, neo_config.SURREAL_DB)
    return db


def load_master_index(path: Path) -> dict[str, tuple[int, str]]:
    """item_uuid -> (interview_id, speaker_role), from the unblinded sample."""
    index = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            index[row["item_uuid"]] = (int(row["interview_id"]), row["speaker_role"])
    return index


def load_annotations(path: Path) -> list[sqlite3.Row]:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT sentence_id, annotator, groups_json, garbled, note "
        "FROM annotations WHERE groups_json != '[]' ORDER BY sentence_id, annotator"
    ).fetchall()
    conn.close()
    return rows


def word_id_components(record_id: RecordID) -> dict:
    """Decompose a Word RecordID into plain JSON-safe fields.

    `str(RecordID)` does NOT round-trip for this composite id — it falls back
    to Python's dataclass repr for the nested Player reference instead of
    SurrealQL syntax (`Word:[169, RecordID(table_name=Player, ...), 3]`,
    not valid SurrealQL). Storing the components directly sidesteps that
    entirely; `to_record_id` below reconstructs the exact same RecordID a
    consumer (e.g. VR_NEG_FACES's `upload_negations`) needs.
    """
    timestamp, player, word_index = record_id.id
    player_eid, player_role = player.id
    return {"timestamp": timestamp, "player_eid": player_eid, "player_role": player_role, "word_index": word_index}


def to_record_id(components: dict) -> RecordID:
    return RecordID("Word", [
        components["timestamp"],
        RecordID("Player", [components["player_eid"], components["player_role"]]),
        components["word_index"],
    ])


class WordResolver:
    """Fetches and caches each (eid, role)'s full Word list, and locates a
    sentence's word range within it."""

    def __init__(self, db):
        self.db = db
        self._words_cache: dict[tuple[int, str], list[dict]] = {}
        self._joined_cache: dict[tuple[int, str], str] = {}

    def words_for(self, eid: int, role: str) -> tuple[list[dict], str]:
        key = (eid, role)
        if key not in self._words_cache:
            words = self.db.query(
                "SELECT id, text, index, wavStart, wavEnd FROM Word WHERE player = $player ORDER BY index",
                {"player": RecordID("Player", [eid, role])},
            )
            self._words_cache[key] = words
            self._joined_cache[key] = " ".join(w["text"] for w in words)
        return self._words_cache[key], self._joined_cache[key]

    def locate(self, eid: int, role: str, text: str) -> list[dict] | None:
        """Returns the matching Word rows in order, or None if the sentence
        text isn't found or isn't a unique substring of the role's stream."""
        words, full = self.words_for(eid, role)
        if full.count(text) != 1:
            return None
        pos = full.find(text)
        if pos > 0 and full[pos - 1] != " ":
            return None  # matched mid-word, not on a word boundary
        start_idx = full[:pos].count(" ") if pos > 0 else 0
        n_words = len(text.split())
        matched = words[start_idx:start_idx + n_words]
        if " ".join(w["text"] for w in matched) != text:
            return None
        return matched


def _check_roundtrip() -> None:
    original = RecordID("Word", [1774352137093, RecordID("Player", [32, "Interviewee"]), 3])
    rebuilt = to_record_id(word_id_components(original))
    assert rebuilt == original, (rebuilt, original)


def main():
    _check_roundtrip()

    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", type=Path, default=config.ANNOTATIONS_DB)
    ap.add_argument("--out", type=Path, default=REVIEW_DIR / "negation_mapping.json")
    args = ap.parse_args()

    master_index = load_master_index(MASTER_SAMPLE_CSV)
    print(f"master sample: {len(master_index)} items")

    ann_rows = load_annotations(args.annotations)
    print(f"annotation rows with at least one negation group: {len(ann_rows)}")

    predicted_conn = sqlite3.connect(f"file:{config.PREDICTED_DB}?mode=ro", uri=True)
    predicted_conn.row_factory = sqlite3.Row

    db = connect()
    resolver = WordResolver(db)

    records = []
    skipped = []
    for row in ann_rows:
        sentence_id = row["sentence_id"]
        srow = predicted_conn.execute("SELECT * FROM sentences WHERE id = ?", (sentence_id,)).fetchone()
        if srow is None:
            skipped.append({"sentence_id": sentence_id, "annotator": row["annotator"],
                             "reason": "sentence id not in predicted.sqlite"})
            continue
        sentence_words = [w["text"] for w in json.loads(srow["words_json"])]
        sentence_text = " ".join(sentence_words)

        if sentence_id not in master_index:
            skipped.append({"sentence_id": sentence_id, "annotator": row["annotator"],
                             "reason": "item_uuid not found in master (unblinded) sample CSV"})
            continue
        eid, role = master_index[sentence_id]

        matched_words = resolver.locate(eid, role, sentence_text)
        if matched_words is None:
            skipped.append({"sentence_id": sentence_id, "annotator": row["annotator"],
                             "reason": f"sentence text not a unique substring of exp{eid} {role}'s word stream"})
            continue

        groups = json.loads(row["groups_json"])
        for group in groups:
            cue_idxs = sorted({e["i"] for e in group.get("cue", [])})
            scope_idxs = sorted({e["i"] for e in group.get("scope", [])})
            if not cue_idxs:
                continue  # a scope-only group can't happen (server validates this on submit)
            records.append({
                "annotator": row["annotator"],
                "item_uuid": sentence_id,
                "interview_id": eid,
                "speaker_role": role,
                "cue_tokens": [word_id_components(matched_words[i]["id"]) for i in cue_idxs],
                "scope_tokens": [word_id_components(matched_words[i]["id"]) for i in scope_idxs],
                "cue_text": [sentence_words[i] for i in cue_idxs],
                "scope_text": [sentence_words[i] for i in scope_idxs],
            })

    predicted_conn.close()

    # Prove the round trip: components -> RecordID must reproduce a real Word
    # id that's actually in the DB (not just structurally well-formed).
    for r in records:
        for token in r["cue_tokens"] + r["scope_tokens"]:
            rid = to_record_id(token)
            words, _ = resolver.words_for(token["player_eid"], token["player_role"])
            assert any(w["id"] == rid for w in words), f"round-trip mismatch for {token}"

    args.out.write_text(json.dumps(records, indent=2, ensure_ascii=False))
    print(f"\n{len(records)} negation records ({len({r['item_uuid'] for r in records})} sentences) "
          f"-> {args.out}")
    if skipped:
        print(f"{len(skipped)} annotation rows skipped:")
        for s in skipped:
            print(f"  {s['sentence_id']} / {s['annotator']}: {s['reason']}")
    else:
        print("nothing skipped — every negation group resolved to real Word records.")


if __name__ == "__main__":
    main()

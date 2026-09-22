"""One-time offline export into a read-only predicted.sqlite the hosted
review app ships with, in two shapes:

  documents  one row per (experiment, role) — the FULL word list from
             SurrealDB, for the transcript-correction page (one annotator
             gets one whole audio file to check against the reference
             transcript).
  sentences  the full 1,422-sentence stratified sample from
             ../data/neg_samples/neg_anno_annotation_items.csv (built by
             faces-dataset-pre-study/psrc/main_utils/create_neg_anno_sample.py
             — see SAMPLING_MANIFESTO.md there). Already deduplicated,
             interview/speaker-blinded, and in its intended annotation
             order. Every sentence starts blank (`predicted_json = "[]"`) —
             this is a from-scratch annotation pass, not a
             validate-the-tagger pass.

    python neo/negation/faces-dataset-pre-study/review/build_cache.py

Needs the SurrealDB credentials (neo/config.py) for the documents half.
Doesn't belong in the always-on hosted container, so this runs locally, not
inside Docker.

Re-run whenever the transcripts change; a re-run overwrites predicted.sqlite
in place. Document ids (one per (eid, role)) are stable across re-runs.
Sentence ids (item_uuid) are stable across re-runs of the CSV too, since
they're derived from interview/role/sentence-text, not row position.
"""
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
from sentencize import sentence_boundaries  # noqa: E402

SENTENCES_CSV = SUBMODULE_ROOT / "data" / "neg_samples" / "neg_anno_annotation_items.csv"


def connect():
    db = Surreal(neo_config.SURREAL_URL)
    db.signin({
        "username": neo_config.SURREAL_USER,
        "password": neo_config.SURREAL_PASS,
        "namespace": neo_config.SURREAL_NS,
    })
    db.use(neo_config.SURREAL_NS, neo_config.SURREAL_DB)
    return db


def fetch_players(db) -> list[tuple[int, str]]:
    # Only players from experiments flagged validInterview — same restriction
    # create_neg_anno_sample.py applies for the sentence-track CSV (`WHERE
    # experiment.validInterview`). Player's id doesn't reference Experiment
    # directly, so filter by the id's own experiment number instead.
    valid_eids = {
        r["id"].id for r in db.query("SELECT id FROM Experiment WHERE validInterview = true")
    }
    rows = db.query("SELECT id FROM Player")
    players = sorted({tuple(r["id"].id) for r in rows})
    return [(eid, role) for eid, role in players if eid in valid_eids]


def fetch_words(db, eid: int, role: str) -> list[dict]:
    return db.query(
        "SELECT text, index, wavStart, wavEnd FROM Word WHERE player = $player ORDER BY index",
        {"player": RecordID("Player", [eid, role])},
    )


def build_documents(db) -> list[dict]:
    documents = []
    for eid, role in fetch_players(db):
        words = fetch_words(db, eid, role)
        if not words:
            continue
        bounds = sentence_boundaries([w["text"] for w in words])
        documents.append({
            "id": f"{eid:02d}_{role}", "eid": eid, "role": role,
            # Raw reference, kept for any future word-level use (e.g. WER); the
            # transcript-correction page itself edits at line granularity below.
            "words_json": json.dumps([
                {"i": i, "text": words[i]["text"],
                 "start": words[i]["wavStart"], "end": words[i]["wavEnd"]}
                for i in range(len(words))
            ]),
            "lines_json": json.dumps([
                {"start": words[s]["wavStart"], "end": words[e - 1]["wavEnd"],
                 "text": " ".join(words[i]["text"] for i in range(s, e))}
                for s, e in bounds
            ]),
        })
        print(f"  exp {eid:02d} {role}: {len(words)} words -> {len(bounds)} sentences")
    return documents


def build_sentences_from_csv(path: Path) -> list[dict]:
    """The blinded annotation-facing CSV: no interview_id/speaker_id/split,
    already deduplicated and ordered by `presentation_order`. Words are a
    plain whitespace split of `text` — good enough for the click-to-mark
    cue/scope UI, same as the old primitive tokenization."""
    sentences = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            words = row["text"].split()
            sentences.append({
                "id": row["item_uuid"],
                "role": row["speaker_role"],
                "sent_idx": int(row["presentation_order"]),
                "word_start": 0,
                "word_end": len(words),
                "words_json": json.dumps([{"i": i, "text": w} for i, w in enumerate(words)]),
                "predicted_json": "[]",
            })
    sentences.sort(key=lambda s: s["sent_idx"])
    return sentences


def write_sqlite(documents: list[dict], sentences: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    conn = sqlite3.connect(out_path)
    conn.execute(
        """
        CREATE TABLE documents (
            id TEXT PRIMARY KEY, eid INTEGER, role TEXT,
            words_json TEXT, lines_json TEXT
        )
        """
    )
    conn.executemany(
        "INSERT INTO documents VALUES (:id, :eid, :role, :words_json, :lines_json)",
        documents,
    )
    conn.execute(
        """
        CREATE TABLE sentences (
            id TEXT PRIMARY KEY, role TEXT, sent_idx INTEGER,
            word_start INTEGER, word_end INTEGER, words_json TEXT, predicted_json TEXT
        )
        """
    )
    conn.executemany(
        "INSERT INTO sentences VALUES (:id, :role, :sent_idx, :word_start, :word_end, "
        ":words_json, :predicted_json)",
        sentences,
    )
    conn.commit()
    conn.close()


def main():
    print(f"connecting to {neo_config.SURREAL_URL} ...")
    db = connect()
    documents = build_documents(db)
    sentences = build_sentences_from_csv(SENTENCES_CSV)

    write_sqlite(documents, sentences, config.PREDICTED_DB)
    print(f"{len(documents)} documents, {len(sentences)} sentences (from {SENTENCES_CSV.name}) "
          f"-> {config.PREDICTED_DB}")


if __name__ == "__main__":
    main()

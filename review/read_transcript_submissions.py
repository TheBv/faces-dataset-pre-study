"""Read submitted transcript corrections and diff them against the reference
transcript, to confirm `transcripts.lines_json` is parseable/interpretable —
every line is classified as unchanged, edited, cleared ("not said", kept as
an empty reference line), inserted (no timestamp — not in the reference), or
removed (a reference line no submitted line points back to).

Pure local SQLite — no SurrealDB needed. Reads `documents.lines_json` (the
reference) from `data/predicted.sqlite` and `transcripts.lines_json` (the
correction) from an annotations.sqlite.

    python neo/negation/faces-dataset-pre-study/review/read_transcript_submissions.py \
        [--annotations path/to/annotations.sqlite]
"""
import argparse
import json
import sqlite3
from pathlib import Path

import config

REVIEW_DIR = Path(__file__).resolve().parent


def load_reference(doc_id: str) -> list[dict]:
    conn = sqlite3.connect(f"file:{config.PREDICTED_DB}?mode=ro", uri=True)
    row = conn.execute("SELECT lines_json FROM documents WHERE id = ?", (doc_id,)).fetchone()
    conn.close()
    if row is None:
        raise ValueError(f"unknown document id {doc_id!r}")
    return json.loads(row[0])


def diff_lines(reference: list[dict], submitted: list[dict]) -> list[dict]:
    ref_by_start = {line["start"]: line for line in reference}
    seen_starts = set()
    changes = []
    for line in submitted:
        start = line.get("start")
        if start is None:
            changes.append({"kind": "inserted", "text": line["text"]})
            continue
        seen_starts.add(start)
        ref_line = ref_by_start.get(start)
        if ref_line is None:
            changes.append({"kind": "inserted (unmatched timestamp)", "text": line["text"]})
        elif line["text"].strip() == "":
            changes.append({"kind": "cleared (not said)", "reference_text": ref_line["text"]})
        elif line["text"] != ref_line["text"]:
            changes.append({"kind": "edited", "reference_text": ref_line["text"], "new_text": line["text"]})
        # else: unchanged, not reported
    for line in reference:
        if line["start"] not in seen_starts:
            changes.append({"kind": "removed", "reference_text": line["text"]})
    return changes


def read_submissions(annotations_path: Path) -> None:
    conn = sqlite3.connect(f"file:{annotations_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM transcripts ORDER BY doc_id, annotator").fetchall()
    conn.close()

    print(f"{len(rows)} transcript submissions")
    for row in rows:
        reference = load_reference(row["doc_id"])
        submitted = json.loads(row["lines_json"])
        changes = diff_lines(reference, submitted)

        print(f"\n=== {row['doc_id']} / {row['annotator']} "
              f"(done={bool(row['done'])}, {len(reference)} reference lines -> {len(submitted)} submitted) ===")
        if row["note"]:
            print(f"  note: {row['note']}")
        if not changes:
            print("  no changes from the reference transcript")
            continue
        for c in changes:
            if c["kind"] == "inserted" or c["kind"].startswith("inserted"):
                print(f"  + {c['kind']}: {c['text']!r}")
            elif c["kind"] == "removed":
                print(f"  - removed: {c['reference_text']!r}")
            elif c["kind"] == "cleared (not said)":
                print(f"  x cleared (not said): {c['reference_text']!r}")
            else:
                print(f"  ~ edited: {c['reference_text']!r} -> {c['new_text']!r}")


def _check_diff_lines() -> None:
    reference = [
        {"start": 0.0, "end": 1.0, "text": "Hallo."},
        {"start": 1.0, "end": 2.0, "text": "Wie geht es dir?"},
        {"start": 2.0, "end": 3.0, "text": "Tschuss."},
    ]
    submitted = [
        {"start": 0.0, "end": 1.0, "text": "Hallo."},          # unchanged
        {"start": 1.0, "end": 2.0, "text": "Wie geht's dir?"},  # edited
        {"text": "Ein Zwischensatz."},                          # inserted
        # line at start=2.0 ("Tschuss.") is entirely missing -> removed
    ]
    changes = diff_lines(reference, submitted)
    kinds = sorted(c["kind"] for c in changes)
    assert kinds == ["edited", "inserted", "removed"], kinds
    print("ok:", kinds)


if __name__ == "__main__":
    _check_diff_lines()

    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", type=Path, default=config.ANNOTATIONS_DB)
    args = ap.parse_args()
    read_submissions(args.annotations)

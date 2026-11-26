"""Export ALL sentences of selected interviews in the stratified-sample format.

Same pipeline as ``create_neg_anno_sample.py`` (same SurrealDB queries, turn
cleaning, interruption bridging, spaCy segmentation and quality filters), but
instead of sampling, every eligible sentence of the requested interviews is
kept. Output files have exactly the same columns as the stratified sample:

  data/neg_samples/neg_anno_interviews_<ids>.csv                   (= neg_anno_sample.csv)
  data/neg_samples/neg_anno_interviews_<ids>_annotation_items.csv  (= neg_anno_annotation_items.csv)

    python psrc/main_utils/export_interview_sentences.py 12 14 15
    python psrc/main_utils/export_interview_sentences.py 12 14 --exclude-sampled
    python psrc/main_utils/export_interview_sentences.py 12 14 --dedupe

Column semantics that differ from the sample, because nothing is sampled:
  split                  taken from the existing neg_anno_sample.csv for that
                         interview ("unassigned" if the interview is not in it)
  position_stratum       the 1-based turn-position stratum the sentence falls in
  similarity_cluster_*   computed only over the selected interviews (same rule
                         as the sampler), independent of the rest of the corpus
  sampling_method        "complete_interview_export"
  presentation_order /   seeded random order over the exported sentences;
  double_annotate        --double-annotation-fraction of them flagged
item_uuid is the sampler's stable hash, so a sentence that is also in the
stratified sample gets the same item_uuid (drop those with --exclude-sampled).

--dedupe keeps one sentence per similarity cluster within the export (the first
in transcript order): exact repeats after normalisation (case, punctuation,
whitespace) and near-duplicates (difflib ratio >= --near-duplicate-threshold,
>= 6 tokens), the same rule the sampler uses. Threshold 1.0 = exact repeats only.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

try:
    from . import create_neg_anno_sample as sampling
    from .surreal_client import SurrealClientConfig, surreal_client
except ImportError:  # Support ``python psrc/main_utils/export_interview_sentences.py``.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from main_utils import create_neg_anno_sample as sampling
    from main_utils.surreal_client import SurrealClientConfig, surreal_client

EXPORT_METHOD = "complete_interview_export"
UNASSIGNED_SPLIT = "unassigned"
OUTPUT_DIR = sampling.DEFAULT_SAMPLE_PATH.parent


def read_sample_splits(sample_path: Path) -> tuple[dict[str, str], set[str]]:
    """Interview -> split, and the item_uuids already in the stratified sample."""

    if not sample_path.exists():
        return {}, set()
    splits: dict[str, str] = {}
    item_ids: set[str] = set()
    with sample_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            previous = splits.setdefault(row["interview_id"], row["split"])
            if previous != row["split"]:
                raise ValueError(
                    f"Interview {row['interview_id']} has several splits in {sample_path}"
                )
            item_ids.add(row["item_uuid"])
    return splits, item_ids


def build_export_rows(
    interviews: Sequence[sampling.InterviewSentences],
    selected_ids: Sequence[str],
    split_by_interview: Mapping[str, str],
    *,
    random_seed: int = sampling.RANDOM_SEED,
    double_annotation_fraction: float = sampling.DOUBLE_ANNOTATION_FRACTION,
    near_duplicate_threshold: float = sampling.NEAR_DUPLICATE_SIMILARITY_THRESHOLD,
    near_duplicate_min_tokens: int = sampling.NEAR_DUPLICATE_MIN_TOKENS,
    exclude_item_ids: set[str] | None = None,
    dedupe: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Every sentence of the selected interviews as sample-format rows."""

    by_id = {str(sampling._jsonable(i.interview_id)): i for i in interviews}
    missing = [i for i in selected_ids if i not in by_id]
    if missing:
        raise SystemExit(
            f"Unknown interview id(s) {missing}; available: "
            f"{sorted(by_id, key=lambda v: (len(v), v))}"
        )

    # Cluster only within the selected interviews: the export is independent of
    # the rest of the corpus and of any previous sample.
    index = sampling.build_sentence_similarity_index(
        [by_id[i] for i in selected_ids],
        threshold=near_duplicate_threshold,
        min_tokens=near_duplicate_min_tokens,
    )

    rows: list[dict[str, Any]] = []
    for interview_id in selected_ids:
        interview = by_id[interview_id]
        split = split_by_interview.get(interview_id, UNASSIGNED_SPLIT)
        for role in sampling.SPEAKER_ROLES:
            strata = sampling.split_into_position_strata(
                interview.sentences_by_role[role],
                sampling._role_turn_count(interview, role),
            )
            for stratum_number, stratum in enumerate(strata, start=1):
                for sentence in stratum:
                    cluster_id = index.cluster_by_sentence_object[id(sentence)]
                    row = dict(sentence)
                    row.update(
                        {
                            "split": split,
                            "position_stratum": stratum_number,
                            "similarity_cluster_id": cluster_id,
                            "similarity_cluster_size": index.cluster_sizes[cluster_id],
                            "similarity_cluster_interview_count": (
                                index.cluster_interview_counts[cluster_id]
                            ),
                            "scripted_recurrence": (
                                cluster_id in index.scripted_recurrence_clusters
                            ),
                            "sampling_method": EXPORT_METHOD,
                            "random_seed": random_seed,
                        }
                    )
                    rows.append(row)

    # Transcript order within interview and role, like the sample file.
    order = {iid: n for n, iid in enumerate(selected_ids)}
    role_order = {role: n for n, role in enumerate(sampling.SPEAKER_ROLES)}
    rows.sort(
        key=lambda r: (
            order[str(sampling._jsonable(r["interview_id"]))],
            role_order[r["speaker_role"]],
            r["sentence_index_within_role"],
        )
    )

    for row in rows:
        row["item_uuid"] = sampling._stable_item_uuid(row)
    excluded = 0
    if exclude_item_ids:
        kept = [r for r in rows if r["item_uuid"] not in exclude_item_ids]
        excluded = len(rows) - len(kept)
        rows = kept
    duplicates_removed = 0
    if dedupe:
        seen_clusters: set[str] = set()
        kept = []
        for row in rows:
            if row["similarity_cluster_id"] not in seen_clusters:
                seen_clusters.add(row["similarity_cluster_id"])
                kept.append(row)
        duplicates_removed = len(rows) - len(kept)
        rows = kept
    if not rows:
        raise SystemExit("No sentences left to export")

    rng = np.random.default_rng(random_seed)
    annotation_summary = sampling.assign_annotation_metadata(
        rows,
        [by_id[i] for i in selected_ids],
        rng,
        overlap_fraction=double_annotation_fraction,
    )
    per_interview = Counter(str(sampling._jsonable(r["interview_id"])) for r in rows)
    summary = {
        "interviews": list(selected_ids),
        "sentences": len(rows),
        "sentences_per_interview": {i: per_interview[i] for i in selected_ids},
        "sentences_per_role": dict(Counter(r["speaker_role"] for r in rows)),
        "splits": {i: split_by_interview.get(i, UNASSIGNED_SPLIT) for i in selected_ids},
        "excluded_already_sampled": excluded,
        "duplicates_removed": duplicates_removed,
        "double_annotate": sum(bool(r["double_annotate"]) for r in rows),
        **annotation_summary,
    }
    return rows, summary


def output_paths(selected_ids: Sequence[str], out_dir: Path) -> tuple[Path, Path]:
    stem = "neg_anno_interviews_" + "_".join(selected_ids)
    return out_dir / f"{stem}.csv", out_dir / f"{stem}_annotation_items.csv"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("interview_ids", nargs="+", help="interview (experiment) ids")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--sample",
        type=Path,
        default=sampling.DEFAULT_SAMPLE_PATH,
        help="existing stratified sample, source of the split column",
    )
    parser.add_argument(
        "--exclude-sampled",
        action="store_true",
        help="drop sentences that are already in the stratified sample",
    )
    parser.add_argument(
        "--dedupe",
        action="store_true",
        help="keep one sentence per exact/near-duplicate cluster within the export",
    )
    parser.add_argument(
        "--near-duplicate-threshold",
        type=float,
        default=sampling.NEAR_DUPLICATE_SIMILARITY_THRESHOLD,
        help="similarity for near-duplicates (1.0 = exact repeats only)",
    )
    parser.add_argument("--seed", type=int, default=sampling.RANDOM_SEED)
    parser.add_argument(
        "--double-annotation-fraction",
        type=float,
        default=sampling.DOUBLE_ANNOTATION_FRACTION,
    )
    parser.add_argument(
        "--max-interruption-tokens", type=int, default=sampling.MAX_INTERRUPTION_TOKENS
    )
    parser.add_argument("--spacy-model", default="de_core_news_sm")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    selected_ids = list(dict.fromkeys(str(i) for i in args.interview_ids))
    if not 0.0 <= args.double_annotation_fraction <= 1.0:
        raise ValueError("--double-annotation-fraction must be in [0, 1]")

    nlp = sampling.load_sentence_segmenter(args.spacy_model)
    interviewer_mapping = sampling.get_mapping()
    with surreal_client(SurrealClientConfig()) as db:
        query_result = db.query(sampling.query2)
    interviews = sampling.prepare_interviews(
        query_result,
        nlp,
        interviewer_mapping=interviewer_mapping,
        max_interruption_tokens=args.max_interruption_tokens,
    )

    split_by_interview, sampled_ids = read_sample_splits(args.sample)
    rows, summary = build_export_rows(
        interviews,
        selected_ids,
        split_by_interview,
        random_seed=args.seed,
        double_annotation_fraction=args.double_annotation_fraction,
        exclude_item_ids=sampled_ids if args.exclude_sampled else None,
        dedupe=args.dedupe,
        near_duplicate_threshold=args.near_duplicate_threshold,
    )
    if not args.exclude_sampled:
        summary["already_in_stratified_sample"] = sum(
            r["item_uuid"] in sampled_ids for r in rows
        )

    full_path, items_path = output_paths(selected_ids, args.out_dir)
    sampling.write_csv(full_path, rows, sampling.SAMPLE_FIELDNAMES)
    sampling.write_csv(
        items_path,
        sorted(rows, key=lambda r: int(r["presentation_order"])),
        sampling.ANNOTATION_FIELDNAMES,
    )
    summary["output_files"] = {"sample_format": str(full_path), "annotation_items": str(items_path)}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

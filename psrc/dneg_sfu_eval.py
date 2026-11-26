"""Evaluate the published D-NEG GAT models trained on SFU on a chosen set of interviews.

    python psrc/dneg_sfu_eval.py 12 14 15                 # interview ids from data/neg_corpus
    python psrc/dneg_sfu_eval.py 12 14 --name pilot --bootstrap 2000
    python psrc/dneg_sfu_eval.py --list                    # available interview ids

Models: D-NEG/cue-gat-de-sfu and D-NEG/scope-gat-de-sfu (override with --cue-model/--scope-model).
Sentences: all annotated sentences of the given interviews (data/neg_corpus/by_interview), with
both annotators' raw annotations taken from data/neg_annotations/aggregated/reference.jsonl.

Scored against every annotation that exists for these sentences:
  - each annotator separately, and both pooled ("individual annotators", consolidation-free),
  - the consolidated reference (cue: union, scope: Dawid-Skene),
  - human agreement (annotator vs. annotator) on the same sentences, as the upper bound.
Scope is predicted with the gold cue given: once with each annotator's own cues (scored against
that annotator's scope) and once with the consolidated cues (scored against the reference scope).
Cue tokens are never scope targets.

No seeds: inference with a fixed published model is deterministic (eval mode, no dropout, no
sampling), so repeated runs give identical predictions. Uncertainty comes from the data instead:
95% bootstrap CIs over interviews (over sentences when fewer than 5 interviews are given).

Output (data/RESULTS/DNEG_SFU/<name>/): predictions.jsonl, metrics.json, report.md.
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import cv_main as cv  # noqa: E402  (sets HF_HOME, provides gold/prediction/scoring helpers)

CORPUS_DIR = cv.DATA / "neg_corpus" / "by_interview"
REFERENCE = cv.DATA / "neg_annotations" / "aggregated" / "reference.jsonl"
OUT_ROOT = cv.DATA / "RESULTS" / "DNEG_SFU"


def available_interviews():
    return sorted((p.stem for p in CORPUS_DIR.glob("*.jsonl")), key=int)


def load_records(interview_ids):
    """Reference records (with raw per-annotator annotations) of all corpus sentences of the interviews."""
    missing = [i for i in interview_ids if not (CORPUS_DIR / f"{i}.jsonl").exists()]
    if missing:
        raise SystemExit(f"unknown interview ids {missing}; available: {' '.join(available_interviews())}")
    interview_of = {}
    for iv in interview_ids:
        for line in open(CORPUS_DIR / f"{iv}.jsonl", encoding="utf-8"):
            interview_of[json.loads(line)["sentence_id"]] = iv
    records = [r for r in map(json.loads, open(REFERENCE, encoding="utf-8")) if r["sentence_id"] in interview_of]
    if len(records) != len(interview_of):
        raise SystemExit(f"{len(interview_of) - len(records)} corpus sentences missing in {REFERENCE}")
    return records, interview_of


def score(records, units_of, cue_preds, scope_preds):
    """Counts per bootstrap unit: {(task, gold): array (n_units, 5)}, incl. human agreement."""
    n = len(set(units_of.values()))
    counts = defaultdict(lambda: cv.new_counts(n))
    for rec in records:
        sid, u = rec["sentence_id"], units_of[rec["sentence_id"]]
        anns = cv.annotator_groups(rec)
        pred_cue = cue_preds[sid]
        # cue
        counts_ref = set(rec["cue_union_indices"])
        cv.counts_add(counts[("cue", "reference")][u], pred_cue, counts_ref)
        cue_sets = {a: {i for cue, _ in g for i in cue} for a, g in anns.items()}
        for a, gold in cue_sets.items():
            cv.counts_add(counts[("cue", "annotators")][u], pred_cue, gold)
            cv.counts_add(counts[("cue", f"annotator:{a}")][u], pred_cue, gold)
            for b, other in cue_sets.items():
                if a != b:
                    cv.counts_add(counts[("cue", "human")][u], cue_sets[a], other)
        # scope with gold cues
        for g in rec["groups"]:
            cue = tuple(g["cue_indices"])
            cv.counts_add(counts[("scope", "reference")][u], scope_preds[(sid, cue)] - set(cue),
                          set(g["scope_indices"]) - set(cue))
        for a, groups in anns.items():
            for cue, scope in groups:
                pred = scope_preds[(sid, cue)] - set(cue)
                cv.counts_add(counts[("scope", "annotators")][u], pred, scope - set(cue))
                cv.counts_add(counts[("scope", f"annotator:{a}")][u], pred, scope - set(cue))
            for b, other in anns.items():
                if a == b:
                    continue
                other_scopes = dict(other)
                for cue, scope in groups:
                    if cue in other_scopes:  # scopes are only comparable for the same cue
                        cv.counts_add(counts[("scope", "human")][u], scope - set(cue), other_scopes[cue] - set(cue))
    return counts


def summarise(counts, n_boot, seed):
    import numpy as np
    n_units = next(iter(counts.values())).shape[0]
    weights = np.random.default_rng(seed).multinomial(n_units, [1 / n_units] * n_units, size=n_boot).astype(float)
    rows = []
    for (task, gold), c in sorted(counts.items()):
        m = cv.metrics_from(c.sum(axis=0))
        low, high = np.percentile(cv.bootstrap_f1([c], weights), [2.5, 97.5])
        rows.append({"task": task, "gold": gold, **m, "f1_ci_low": float(low), "f1_ci_high": float(high)})
    return rows


GOLD_LABELS = {"annotators": "individual annotators (pooled)", "reference": "consolidated reference",
               "human": "human: annotator vs. annotator"}


def write_report(path, rows, meta):
    lines = [f"# D-NEG SFU (GAT) on interviews {', '.join(meta['interviews'])}", "",
             f"Cue model `{meta['cue_model']}`, scope model `{meta['scope_model']}`. "
             f"{meta['sentences']} sentences, {meta['scope_groups']} consolidated negation groups. "
             f"Word-level micro P/R/F1; 95% CI from {meta['bootstrap']} bootstrap replicates over "
             f"{meta['bootstrap_unit']}s. Scope is predicted with the gold cue given. "
             f"{meta['truncated']} inputs were truncated.", ""]
    for task in ("cue", "scope"):
        lines += [f"## {task}", "", "| gold | P | R | F1 | 95% CI | exact | units |", "|---|---|---|---|---|---|---|"]
        task_rows = [r for r in rows if r["task"] == task]
        order = ["annotators"] + sorted(r["gold"] for r in task_rows if r["gold"].startswith("annotator:")) \
            + ["reference", "human"]
        for gold in order:
            r = next(x for x in task_rows if x["gold"] == gold)
            label = GOLD_LABELS.get(gold, gold.replace("annotator:", "annotator "))
            if gold == "human":
                label = f"*{label}*"
            lines.append(f"| {label} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | "
                         f"[{r['f1_ci_low']:.3f}, {r['f1_ci_high']:.3f}] | {r['exact_match']:.3f} | {r['units']} |")
        lines.append("")
    lines += ["Units: sentences per annotation (cue) or negation groups per annotation (scope). Human scope "
              "agreement only covers groups where both annotators marked the identical cue."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("interviews", nargs="*", help="interview ids (as in data/neg_corpus/by_interview)")
    ap.add_argument("--list", action="store_true", help="print the available interview ids and exit")
    ap.add_argument("--cue-model", default="D-NEG/cue-gat-de-sfu")
    ap.add_argument("--scope-model", default="D-NEG/scope-gat-de-sfu")
    ap.add_argument("--name", help="output folder name (default: interview ids joined by '_')")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--bootstrap-seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--device", help="e.g. cuda:0 or cpu (default: cuda:0 if available)")
    args = ap.parse_args()

    if args.list:
        print(" ".join(available_interviews()))
        return
    if not args.interviews:
        ap.error("give at least one interview id (or --list)")
    interview_ids = list(dict.fromkeys(str(i) for i in args.interviews))
    records, interview_of = load_records(interview_ids)

    by_interview = len(interview_ids) >= 5
    unit_keys = interview_ids if by_interview else [r["sentence_id"] for r in records]
    unit_index = {k: i for i, k in enumerate(unit_keys)}
    units_of = {r["sentence_id"]: unit_index[interview_of[r["sentence_id"]] if by_interview else r["sentence_id"]]
                for r in records}

    import torch
    from dneg_local.evaluation import load_component

    preds, truncated = {}, 0
    for task, repo in (("cue", args.cue_model), ("scope", args.scope_model)):
        print(f"=== {task}: {repo} ===")
        component = load_component(task, repo, "dneg", "gat", args.device, args.max_length)
        preds[task], n_trunc = cv.run_predictions(task, component, cv.prediction_inputs(records, task),
                                                  args.batch_size)
        truncated += n_trunc
        del component
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    cue_preds = {p["sentence_id"]: set(p["pred"]) for p in preds["cue"]}
    scope_preds = {(p["sentence_id"], tuple(p["cue"])): set(p["pred"]) for p in preds["scope"]}

    rows = summarise(score(records, units_of, cue_preds, scope_preds), args.bootstrap, args.bootstrap_seed)
    meta = {"interviews": interview_ids, "cue_model": args.cue_model, "scope_model": args.scope_model,
            "sentences": len(records), "scope_groups": sum(len(r["groups"]) for r in records),
            "bootstrap": args.bootstrap, "bootstrap_unit": "interview" if by_interview else "sentence",
            "truncated": truncated}

    out = args.out_root / (args.name or "_".join(interview_ids))
    out.mkdir(parents=True, exist_ok=True)
    scopes_by_sid = defaultdict(list)
    for p in preds["scope"]:
        scopes_by_sid[p["sentence_id"]].append({"cue": p["cue"], "scope": p["pred"]})
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            sid = r["sentence_id"]
            f.write(json.dumps({"interview_id": interview_of[sid], "sentence_id": sid, "tokens": r["tokens"],
                                "pred_cue": sorted(cue_preds[sid]), "pred_scopes": scopes_by_sid[sid]},
                               ensure_ascii=False) + "\n")
    (out / "metrics.json").write_text(json.dumps({"meta": meta, "results": rows}, indent=2), encoding="utf-8")
    write_report(out / "report.md", rows, meta)
    print((out / "report.md").read_text(encoding="utf-8"))
    print(f"-> {out}")


if __name__ == "__main__":
    main()

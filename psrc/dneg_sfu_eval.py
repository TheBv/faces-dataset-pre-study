"""Evaluate the published D-NEG GAT models trained on SFU on a chosen set of interviews.

    python psrc/dneg_sfu_eval.py 12 14 15                 # interview ids from data/neg_corpus
    python psrc/dneg_sfu_eval.py 12 14 --name pilot --bootstrap 2000   # add bootstrap CIs
    python psrc/dneg_sfu_eval.py --list                    # available interview ids
    python psrc/dneg_sfu_eval.py 36 14 2 15 \
        --reference data/VFN_rebuttal/aggregated/reference.jsonl \
        --sample data/neg_samples/neg_anno_interviews_36_14_2_15.csv   # any other annotated set

Models: D-NEG/cue-gat-de-sfu and D-NEG/scope-gat-de-sfu (override with --cue-model/--scope-model).
Sentences: all annotated sentences of the given interviews (data/neg_corpus/by_interview), with
both annotators' raw annotations taken from data/neg_annotations/aggregated/reference.jsonl.
With --reference/--sample: the sentences of --reference (aggregate_negation_annotations.py output),
mapped to interviews through the sample CSV (item_uuid -> interview_id).

Scored against every annotation that exists for these sentences:
  - each annotator separately, and both pooled ("individual annotators", consolidation-free),
  - the consolidated reference (cue: union, scope: Dawid-Skene),
  - human agreement (annotator vs. annotator) on the same sentences, as the upper bound.
Scope is predicted with the gold cue given: once with each annotator's own cues (scored against
that annotator's scope) and once with the consolidated cues (scored against the reference scope).
Cue tokens are never scope targets.

No seeds: inference with a fixed published model is deterministic (eval mode, no dropout, no
sampling), so repeated runs give identical predictions. The report gives point values only.
Optional --bootstrap N adds 95% bootstrap CIs over interviews (over sentences when fewer than 5
interviews are given): sampling uncertainty of the evaluated sentences, not model variation.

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


def load_records_from_sample(interview_ids, reference, sample):
    """All reference records whose sample row belongs to one of the interviews."""
    import csv
    with open(sample, encoding="utf-8", newline="") as f:
        interview_of_all = {r["item_uuid"]: r["interview_id"] for r in csv.DictReader(f)}
    missing = sorted(set(interview_ids) - set(interview_of_all.values()))
    if missing:
        raise SystemExit(f"interview ids {missing} not in {sample}")
    records = [r for r in map(json.loads, open(reference, encoding="utf-8"))
               if interview_of_all.get(r["sentence_id"]) in interview_ids]
    if not records:
        raise SystemExit(f"no sentences of {interview_ids} in {reference}")
    return records, {r["sentence_id"]: interview_of_all[r["sentence_id"]] for r in records}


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


def new_counts(n):
    import numpy as np
    return np.zeros((n, 6), dtype=float)  # tp, fp, fn, exact, units, tn per bootstrap unit


def counts_add(row, pred, gold, n_tokens):
    """Add one comparison; n_tokens = size of the token set both labelings range over."""
    cv.counts_add(row, pred, gold)
    row[5] += n_tokens - len(pred | gold)


def agreement_from(s):
    """Cohen's kappa and nominal Krippendorff's alpha from summed (..., 6) counts.

    Two coders (prediction/annotator vs. annotator) label every token X or O, so no ratings are
    missing. Kappa uses each coder's own marginals, alpha the pooled ones.
    """
    import numpy as np
    s = np.asarray(s, dtype=float)
    tp, fp, fn, tn = s[..., 0], s[..., 1], s[..., 2], s[..., 5]
    n = tp + fp + fn + tn
    with np.errstate(divide="ignore", invalid="ignore"):
        p_obs = (tp + tn) / n
        p_exp = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n ** 2
        kappa = np.where(p_exp < 1, (p_obs - p_exp) / (1 - p_exp), np.nan)
        pos, neg = 2 * tp + fp + fn, 2 * tn + fp + fn  # pooled label counts over 2n ratings
        alpha = np.where(pos * neg > 0, 1 - (2 * n - 1) * (fp + fn) / (pos * neg), np.nan)
    return kappa, alpha


def score(records, units_of, cue_preds, scope_preds):
    """Counts per bootstrap unit: {(task, gold): array (n_units, 5)}, incl. human agreement."""
    n = len(set(units_of.values()))
    counts = defaultdict(lambda: new_counts(n))
    for rec in records:
        sid, u = rec["sentence_id"], units_of[rec["sentence_id"]]
        anns = cv.annotator_groups(rec)
        pred_cue = cue_preds[sid]
        n_tok = len(rec["tokens"])
        # cue
        counts_ref = set(rec["cue_union_indices"])
        counts_add(counts[("cue", "reference")][u], pred_cue, counts_ref, n_tok)
        cue_sets = {a: {i for cue, _ in g for i in cue} for a, g in anns.items()}
        for a, gold in cue_sets.items():
            counts_add(counts[("cue", "annotators")][u], pred_cue, gold, n_tok)
            counts_add(counts[("cue", f"annotator:{a}")][u], pred_cue, gold, n_tok)
            for b, other in cue_sets.items():
                if a != b:
                    counts_add(counts[("cue", "human")][u], cue_sets[a], other, n_tok)
        # scope with gold cues
        for g in rec["groups"]:
            cue = tuple(g["cue_indices"])
            counts_add(counts[("scope", "reference")][u], scope_preds[(sid, cue)] - set(cue),
                       set(g["scope_indices"]) - set(cue), n_tok - len(set(cue)))
        for a, groups in anns.items():
            for cue, scope in groups:
                pred = scope_preds[(sid, cue)] - set(cue)
                counts_add(counts[("scope", "annotators")][u], pred, scope - set(cue), n_tok - len(set(cue)))
                counts_add(counts[("scope", f"annotator:{a}")][u], pred, scope - set(cue), n_tok - len(set(cue)))
            for b, other in anns.items():
                if a == b:
                    continue
                other_scopes = dict(other)
                for cue, scope in groups:
                    if cue in other_scopes:  # scopes are only comparable for the same cue
                        counts_add(counts[("scope", "human")][u], scope - set(cue), other_scopes[cue] - set(cue),
                                   n_tok - len(set(cue)))
        # end-to-end over every sentence: predicted cues -> predicted scope, per-sentence scope words
        # (cue words excluded on each side) against each annotator's own cues and scopes
        pred_e2e = (scope_preds[(sid, tuple(sorted(pred_cue)))] - pred_cue) if pred_cue else set()
        gold_e2e = {a: set().union(set(), *(sc for _, sc in g)) - cue_sets[a] for a, g in anns.items()}
        for a, gold in gold_e2e.items():
            counts_add(counts[("scope_e2e", "annotators")][u], pred_e2e, gold, n_tok)
            counts_add(counts[("scope_e2e", f"annotator:{a}")][u], pred_e2e, gold, n_tok)
            for b, other in gold_e2e.items():
                if a != b:
                    counts_add(counts[("scope_e2e", "human")][u], gold, other, n_tok)
        ref_e2e = set().union(set(), *(g["scope_indices"] for g in rec["groups"])) - counts_ref
        counts_add(counts[("scope_e2e", "reference")][u], pred_e2e, ref_e2e, n_tok)
        # every sentence, gold cues given: per-negation predictions for an annotator's own cues, joined per
        # sentence, against that annotator's per-sentence scope (no negation -> nothing on either side)
        for a, groups in anns.items():
            pred = set().union(set(), *(scope_preds[(sid, cue)] for cue, _ in groups)) - cue_sets[a]
            counts_add(counts[("scope_gold_all", "annotators")][u], pred, gold_e2e[a], n_tok)
            counts_add(counts[("scope_gold_all", f"annotator:{a}")][u], pred, gold_e2e[a], n_tok)
            for b in anns:
                if a != b:
                    counts_add(counts[("scope_gold_all", "human")][u], gold_e2e[a], gold_e2e[b], n_tok)
        pred_ref = set().union(set(), *(scope_preds[(sid, tuple(g["cue_indices"]))] for g in rec["groups"]))
        counts_add(counts[("scope_gold_all", "reference")][u], pred_ref - counts_ref, ref_e2e, n_tok)
    return counts


def summarise(counts, n_boot, seed):
    import numpy as np
    n_units = next(iter(counts.values())).shape[0]
    rows = []
    for (task, gold), c in sorted(counts.items()):
        m = cv.metrics_from(c.sum(axis=0)[:5])
        kappa, alpha = (float(x) for x in agreement_from(c.sum(axis=0)))
        row = {"task": task, "gold": gold, **m, "cohen_kappa": kappa, "krippendorff_alpha": alpha,
               "tokens": int(c[:, [0, 1, 2, 5]].sum())}
        if n_boot:
            weights = np.random.default_rng(seed).multinomial(n_units, [1 / n_units] * n_units,
                                                              size=n_boot).astype(float)
            boot_kappa, boot_alpha = agreement_from(weights @ c)
            for name, boot in (("f1", cv.bootstrap_f1([c], weights)), ("kappa", boot_kappa), ("alpha", boot_alpha)):
                row[f"{name}_ci_low"], row[f"{name}_ci_high"] = (float(x) for x in np.nanpercentile(boot, [2.5, 97.5]))
        rows.append(row)
    return rows


TASK_TITLES = {"cue": "cue (all sentences)",
               "scope": "scope per negation, gold cue given",
               "scope_gold_all": "scope, all sentences, gold cue given",
               "scope_e2e": "scope, all sentences (end-to-end: predicted cues -> predicted scope)"}
GOLD_LABELS = {"annotators": "individual annotators (pooled)", "reference": "consolidated reference",
               "human": "human: annotator vs. annotator"}


def write_report(path, rows, meta):
    lines = [f"# D-NEG SFU (GAT) on interviews {', '.join(meta['interviews'])}", "",
             f"Cue model `{meta['cue_model']}`, scope model `{meta['scope_model']}`. "
             f"{meta['sentences']} sentences, {meta['scope_groups']} consolidated negation groups. "
             "Word-level micro P/R/F1. "
             + (f"95% CI from {meta['bootstrap']} bootstrap replicates over {meta['bootstrap_unit']}s. "
                if meta["bootstrap"] else "")
             + f"{meta['truncated']} inputs were truncated.", ""]
    for task in ("cue", "scope", "scope_gold_all", "scope_e2e"):
        ci = " 95% CI |" if meta["bootstrap"] else ""
        header = f"| gold | P | R | F1 |{ci} κ (Cohen) |{ci} α (Krippendorff) |{ci} exact | units |"
        lines += [f"## {TASK_TITLES[task]}", "", header, "|" + "---|" * (header.count("|") - 1)]
        task_rows = [r for r in rows if r["task"] == task]
        order = ["annotators"] + sorted(r["gold"] for r in task_rows if r["gold"].startswith("annotator:")) \
            + ["reference", "human"]
        for gold in order:
            r = next(x for x in task_rows if x["gold"] == gold)
            label = GOLD_LABELS.get(gold, gold.replace("annotator:", "annotator "))
            if gold == "human":
                label = f"*{label}*"
            cells = [label, f"{r['precision']:.3f}", f"{r['recall']:.3f}"]
            for name, key in (("f1", "f1"), ("kappa", "cohen_kappa"), ("alpha", "krippendorff_alpha")):
                cells.append(f"{r[key]:.3f}")
                if meta["bootstrap"]:
                    cells.append(f"[{r[name + '_ci_low']:.3f}, {r[name + '_ci_high']:.3f}]")
            cells += [f"{r['exact_match']:.3f}", str(r["units"])]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["Units: sentences per annotation (cue, scope end-to-end) or negation groups per annotation "
              "(scope per negation). Human scope agreement per negation only covers groups where both "
              "annotators marked the identical cue.", "",
              "Scope, all sentences, gold cue given: every sentence counts. For each annotator, the model gets "
              "that annotator's cues (one scope prediction per negation, as in the per-negation table); its "
              "scope words are joined per sentence and compared with that annotator's scope words per sentence. "
              "Sentences without an annotated negation have no scope on either side. The human row is the "
              "same as in the end-to-end table (each annotator with their own cues).", "",
              "Scope end-to-end: every sentence counts. The model's scope comes from one scope pass with all of "
              "its own predicted cue words marked (as in the D-NEG pipeline); a sentence without predicted cue "
              "has no scope. Gold is each annotator's union of scope words over their negations; humans use "
              "their own cues, so this human row is the agreement of two independent annotations. Cue words "
              "are excluded from each side's scope; all words of the sentence are counted.", "",
              "κ and α are token-level (X/O) agreement between the two sides of each row: all tokens of the "
              "sentence for cue and scope end-to-end, the non-cue tokens of the sentence for scope per negation "
              "(the tokens F1 is computed on). "
              "Pooled rows stack the comparisons with each annotator; the human row counts both directions, "
              "which leaves κ and α unchanged."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("interviews", nargs="*", help="interview ids (as in data/neg_corpus/by_interview)")
    ap.add_argument("--list", action="store_true", help="print the available interview ids and exit")
    ap.add_argument("--reference", type=Path, help="reference.jsonl of another annotated set (needs --sample)")
    ap.add_argument("--sample", type=Path, help="sample CSV mapping item_uuid -> interview_id for --reference")
    ap.add_argument("--cue-model", default="D-NEG/cue-gat-de-sfu")
    ap.add_argument("--scope-model", default="D-NEG/scope-gat-de-sfu")
    ap.add_argument("--name", help="output folder name (default: interview ids joined by '_')")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--bootstrap", type=int, default=0, help="bootstrap replicates for 95%% CIs (0 = none)")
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
    if bool(args.reference) != bool(args.sample):
        ap.error("--reference and --sample go together")
    if args.reference:
        records, interview_of = load_records_from_sample(interview_ids, args.reference, args.sample)
    else:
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
        items = cv.prediction_inputs(records, task)
        if task == "scope":  # end-to-end: one scope pass per sentence with all predicted cue words marked
            have = {(sid, cue) for sid, _, cue in items}
            items += [(r["sentence_id"], r["tokens"], cue) for r in records
                      for cue in [tuple(sorted(cue_preds[r["sentence_id"]]))]
                      if cue and (r["sentence_id"], cue) not in have]
        preds[task], n_trunc = cv.run_predictions(task, component, items, args.batch_size)
        if task == "cue":
            cue_preds = {p["sentence_id"]: set(p["pred"]) for p in preds["cue"]}
        truncated += n_trunc
        del component
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    scope_preds = {(p["sentence_id"], tuple(p["cue"])): set(p["pred"]) for p in preds["scope"]}

    rows = summarise(score(records, units_of, cue_preds, scope_preds), args.bootstrap, args.bootstrap_seed)
    meta = {"interviews": interview_ids, "reference": str(args.reference or REFERENCE), "cue_model": args.cue_model, "scope_model": args.scope_model,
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

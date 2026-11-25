"""Interview-grouped cross-validation for negation cue/scope detection.

The fixed test split has only 3 interviews (37 scope groups). Here every interview is held out
exactly once, so every annotated sentence and negation is a test item once (pooled CV).

Steps (run from the repository root):
    python psrc/cv_main.py folds                       # assign interviews to folds, aggregate per fold
    python psrc/cv_main.py train                       # all tasks x archs x consolidation variants x seeds
    python psrc/cv_main.py train --task scope --arch gat --variants reference --seeds 42
    python psrc/cv_main.py dneg                        # published D-NEG models (out-of-domain) on all data
    python psrc/cv_main.py report                      # tables, human agreement, bootstrap CIs
    python psrc/cv_main.py run --jobs-per-gpu 4        # dneg + train in parallel on all visible GPUs + report

Folds: interviews are balanced across K folds by number of negation groups. Within a fold,
3 training interviews are the validation set (model selection), the rest train. The consolidated
reference is re-aggregated per fold with aggregate_negation_annotations.aggregate(): the
Dawid-Skene parameters are fitted on the fold's training interviews only, so the held-out
labels never shape the aggregation that produces them.

Consolidation strategies (training labels and evaluation gold):
    cue:   reference (= union of annotators' cues), baseline_cue_unanimous
    scope: reference (Dawid-Skene), baseline_scope_union, baseline_scope_intersection
Every model is also scored against each individual annotator. This is independent of any
consolidation and is directly comparable with human-human agreement
(annotator A's labels scored against annotator B's).

`train` saves word-level test predictions per run (data/RESULTS/CV/preds) and then deletes the
model weights (about 830 MB each; pass --keep-models to keep them). Runs whose predictions exist
are skipped, so an interrupted `train` can just be restarted.
Scope is predicted with gold cues: once per distinct cue set (consolidated and each annotator's).
Cue tokens are never scope targets, for gold and predictions alike.
"""
import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

BP = os.path.realpath(os.path.join(os.path.realpath(__file__), "../.."))
os.environ["HF_HOME"] = f"{BP}/data/HF_CACHE"
os.makedirs(os.environ["HF_HOME"], exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

DATA = Path(BP) / "data"
CV_DIR = DATA / "neg_annotations" / "cv"
OUT_DIR = DATA / "RESULTS" / "CV"
PRED_DIR = OUT_DIR / "preds"
CV_MODEL_DIR = DATA / "MODELS" / "CV"

# no consolidation: every annotator's labels as separate examples / one random annotator per sentence /
# only items without disagreement (see write_unconsolidated)
UNCONSOLIDATED = ("annotators_all", "annotator_single", "agreed_only")
CUE_TRAIN_VARIANTS = ("reference", "baseline_cue_unanimous") + UNCONSOLIDATED
SCOPE_TRAIN_VARIANTS = ("reference", "baseline_scope_union", "baseline_scope_intersection") + UNCONSOLIDATED
STRATEGY_LABELS = {
    "reference": {"cue": "union of cues (reference)", "scope": "Dawid-Skene (reference)"},
    "baseline_cue_unanimous": {"cue": "unanimous cues"},
    "baseline_scope_union": {"scope": "union of scopes"},
    "baseline_scope_intersection": {"scope": "intersection of scopes"},
    "annotators_all": {"cue": "no consolidation: all annotations", "scope": "no consolidation: all annotations"},
    "annotator_single": {"cue": "no consolidation: one random annotator", "scope": "no consolidation: one random annotator"},
    "agreed_only": {"cue": "agreed items only", "scope": "agreed items only"},
}
# gold names in the report -> how they are read from reference.jsonl
CUE_GOLDS = ("reference", "baseline_cue_unanimous")
SCOPE_GOLDS = ("reference", "baseline_scope_union", "baseline_scope_intersection")
DNEG_DATASETS = ("bioscope_abstracts", "bioscope_full", "conan", "dt_neg", "sfu", "socc")
METRICS = ("precision", "recall", "f1", "exact_match")


# ----------------------------------------------------------------------------------------------
# folds
# ----------------------------------------------------------------------------------------------

def read_sample(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def assign_folds(groups_per_interview, k, n_val, seed):
    """Greedy balance of negation groups (then interview count) over k folds."""
    interviews = sorted(groups_per_interview, key=lambda i: (-groups_per_interview[i], int(i)))
    cap = math.ceil(len(interviews) / k)
    folds = [[] for _ in range(k)]
    for iv in interviews:
        open_folds = [f for f in range(k) if len(folds[f]) < cap]
        best = min(open_folds, key=lambda f: (sum(groups_per_interview[i] for i in folds[f]), len(folds[f]), f))
        folds[best].append(iv)
    rng = random.Random(seed)
    total = sum(groups_per_interview.values())
    result = []
    for f, test in enumerate(folds):
        rest = sorted((i for i in interviews if i not in test), key=int)
        # validation: n_val training interviews with roughly an average share of negations
        target = total / len(interviews) * n_val
        best_val, best_gap = None, None
        for _ in range(500):
            val = rng.sample(rest, n_val)
            gap = abs(sum(groups_per_interview[i] for i in val) - target)
            if best_gap is None or gap < best_gap:
                best_val, best_gap = val, gap
        val = sorted(best_val, key=int)
        result.append({"fold": f, "test": sorted(test, key=int), "val": val,
                       "train": [i for i in rest if i not in val]})
    return result


def cmd_folds(args):
    from main_utils.aggregate_negation_annotations import aggregate

    sample = read_sample(args.sample)
    reference = [json.loads(l) for l in open(args.reference, encoding="utf-8") if l.strip()]
    interview_of = {r["item_uuid"]: r["interview_id"] for r in sample}
    groups = Counter({r["interview_id"]: 0 for r in sample})
    for rec in reference:
        groups[interview_of[rec["sentence_id"]]] += len(rec["groups"])
    folds = assign_folds(groups, args.k, args.n_val, args.seed)

    CV_DIR.mkdir(parents=True, exist_ok=True)
    for fold in folds:
        split_of = {iv: split for split in ("train", "val", "test") for iv in fold[split]}
        fold_dir = CV_DIR / f"fold{fold['fold']}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        fold_sample = fold_dir / "sample.csv"
        with open(fold_sample, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(sample[0].keys()))
            writer.writeheader()
            for row in sample:
                writer.writerow({**row, "split": split_of[row["interview_id"]]})
        report = aggregate(Path(args.database), fold_sample, fold_dir, include_garbled=args.include_garbled,
                           fit_split="train", strength=args.prior_strength)
        write_unconsolidated(fold_dir)
        fold["scope_groups"] = {s: report["splits"].get(s, {}).get("scope_groups", 0) for s in ("train", "val", "test")}
        fold["sentences"] = {s: report["splits"].get(s, {}).get("sentences", 0) for s in ("train", "val", "test")}
        print(f"fold {fold['fold']}: test interviews {fold['test']}  val {fold['val']}  "
              f"scope groups train/val/test = {fold['scope_groups']['train']}/{fold['scope_groups']['val']}/"
              f"{fold['scope_groups']['test']}")
    meta = {"k": args.k, "n_val": args.n_val, "seed": args.seed, "sample": str(args.sample),
            "database": str(args.database), "include_garbled": args.include_garbled,
            "prior_strength": args.prior_strength, "folds": folds}
    (CV_DIR / "folds.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"-> {CV_DIR / 'folds.json'}")


def write_unconsolidated(fold_dir):
    """CONLL files for the training strategies that do not consolidate (all splits of one fold).

    annotators_all:   each annotator's annotation is its own example (sentence repeated per annotator)
    annotator_single: one annotator per sentence, chosen by a hash of the sentence id (fixed across seeds)
    agreed_only:      cue: sentences where all annotators marked the same cue set;
                      scope: consolidated groups whose annotators gave identical scopes, dropping groups
                      only one of several annotators marked (cue disagreement)
    Sentences rated by a single annotator are kept in every strategy (no disagreement observable).
    """
    import hashlib
    from main_utils.export_negation_conll import write_dataset

    records = [json.loads(l) for l in open(fold_dir / "reference.jsonl", encoding="utf-8")]
    for split in ("train", "val", "test"):
        blocks = {(v, t): [] for v in UNCONSOLIDATED for t in ("cue", "scope")}
        for rec in (r for r in records if r["split"] == split):
            sid, tokens = rec["sentence_id"], rec["tokens"]
            anns = annotator_groups(rec)
            names = sorted(anns)
            single = names[int(hashlib.sha256(sid.encode()).hexdigest(), 16) % len(names)]

            def cue_block(cues, **meta):
                return {"sentence_id": sid, **meta, "rows": [(t, "X" if i in cues else "O") for i, t in enumerate(tokens)]}

            def scope_block(cue, scope, **meta):
                return {"sentence_id": sid, "cue_indices": list(cue), **meta,
                        "rows": [(t, "X" if i in cue else "O", "X" if i in scope else "O") for i, t in enumerate(tokens)]}

            cue_sets = {a: {i for cue, _ in g for i in cue} for a, g in anns.items()}
            for a in names:
                blocks[("annotators_all", "cue")].append(cue_block(cue_sets[a], annotator=a))
                blocks[("annotators_all", "scope")] += [scope_block(c, sc, annotator=a) for c, sc in anns[a]]
            blocks[("annotator_single", "cue")].append(cue_block(cue_sets[single], annotator=single))
            blocks[("annotator_single", "scope")] += [scope_block(c, sc, annotator=single) for c, sc in anns[single]]
            if len({frozenset(c) for c in cue_sets.values()}) == 1:
                blocks[("agreed_only", "cue")].append(cue_block(set(rec["cue_union_indices"])))
            for g in rec["groups"]:
                scopes = {frozenset(src["scope"]) for src in g["sources"]}
                if len(names) == 1 or (len(g["sources"]) >= 2 and len(scopes) == 1 and not g["ambiguous_alignment"]):
                    blocks[("agreed_only", "scope")].append(scope_block(g["cue_indices"], set(next(iter(scopes)))))
        for (variant, task), bl in blocks.items():
            write_dataset(fold_dir / split / f"{variant}.{task}.conll", variant, task, bl)


def load_folds():
    path = CV_DIR / "folds.json"
    if not path.exists():
        raise SystemExit("no folds yet: run `python psrc/cv_main.py folds` first")
    return json.loads(path.read_text(encoding="utf-8"))


def fold_test_records(fold):
    path = CV_DIR / f"fold{fold}" / "reference.jsonl"
    return [r for r in map(json.loads, open(path, encoding="utf-8")) if r["split"] == "test"]


# ----------------------------------------------------------------------------------------------
# gold structures and prediction inputs
# ----------------------------------------------------------------------------------------------

def annotator_groups(rec):
    """{annotator: [(cue tuple, scope set)]} from the raw (subword) annotations of one sentence."""
    from main_utils.export_negation_conll import token_indices
    out = {}
    for ann in rec["annotations"]:
        out[ann["annotator"]] = [(tuple(sorted(token_indices(g["cue"], rec["tokens"]))),
                                  set(token_indices(g["scope"], rec["tokens"]))) for g in ann["groups"]]
    return out


def consolidated_scopes(group):
    sources = [set(s["scope"]) for s in group["sources"]]
    return {"reference": set(group["scope_indices"]),
            "baseline_scope_union": set.union(*sources),
            "baseline_scope_intersection": set.intersection(*sources)}


def prediction_inputs(records, task):
    """[(sentence_id, tokens, cue tuple or None)]; scope: one item per distinct (sentence, cue set)."""
    items = []
    for rec in records:
        if task == "cue":
            items.append((rec["sentence_id"], rec["tokens"], None))
            continue
        cues = {tuple(g["cue_indices"]) for g in rec["groups"]}
        for groups in annotator_groups(rec).values():
            cues |= {cue for cue, _ in groups}
        items.extend((rec["sentence_id"], rec["tokens"], cue) for cue in sorted(cues))
    return items


def run_predictions(task, component, items, batch_size):
    from dneg_local.evaluation import predict
    tokens = [toks for _, toks, _ in items]
    cue_masks = [[int(i in set(cue or ())) for i in range(len(toks))] for _, toks, cue in items]
    preds, n_truncated = predict(task, component, tokens, cue_masks, batch_size)
    return [{"sentence_id": sid, "cue": list(cue) if cue is not None else None,
             "pred": [i for i, p in enumerate(pred) if p]}
            for (sid, _, cue), pred in zip(items, preds)], n_truncated


# ----------------------------------------------------------------------------------------------
# train / dneg
# ----------------------------------------------------------------------------------------------

def write_atomic(path, data):
    """Predictions mark a run as done, so a killed job must never leave a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


def local_pred_path(task, arch, variant, bert_model, fold, seed):
    return PRED_DIR / "local" / f"{task}_{arch}_{variant}_{bert_model.replace('/', '_')}" / f"f{fold}_s{seed}.json"


def plan_train_jobs(args):
    """(seed, fold, task, variant, arch) for every requested run, seed-major."""
    meta = load_folds()
    folds = args.folds if args.folds is not None else [f["fold"] for f in meta["folds"]]
    jobs = []
    for seed in args.seeds:  # seed-major: after the first seed, a complete CV result exists
        for fold in folds:
            for task in args.task:
                allowed = CUE_TRAIN_VARIANTS if task == "cue" else SCOPE_TRAIN_VARIANTS
                for variant in [v for v in (args.variants or allowed) if v in allowed]:
                    for arch in args.arch:
                        jobs.append((seed, fold, task, variant, arch))
    return jobs


def dneg_repos(args):
    return args.dneg or [f"D-NEG/{task}{'-gat' if mode == 'gat' else ''}-de-{ds}"
                         for task in args.task for mode in args.arch for ds in args.datasets]


def dneg_pred_path(repo):
    return PRED_DIR / "dneg" / repo.replace("/", "_") / "all.json"


def cmd_train(args):
    import torch
    from dneg_local import train_cue_gcn, train_cue_plain, train_scope_gcn, train_scope_plain
    from dneg_local.evaluation import load_component

    trainers = {("cue", "plain"): train_cue_plain, ("scope", "plain"): train_scope_plain,
                ("cue", "gat"): train_cue_gcn, ("scope", "gat"): train_scope_gcn}
    bert = args.bert_model.replace("/", "_")
    jobs = plan_train_jobs(args)
    print(f"{len(jobs)} runs planned")
    for n, (seed, fold, task, variant, arch) in enumerate(jobs, 1):
        system = f"{task}_{arch}_{variant}_{bert}"
        pred_path = local_pred_path(task, arch, variant, args.bert_model, fold, seed)
        if pred_path.exists():
            print(f"[{n}/{len(jobs)}] skip {system} fold {fold} seed {seed} (predictions exist)")
            continue
        print(f"[{n}/{len(jobs)}] === {system} fold {fold} seed {seed} ===")
        run_name = f"{system}_f{fold}_s{seed}"
        model_dir = CV_MODEL_DIR / run_name
        trainers[(task, arch)](exp_name=run_name, variant=variant, bert_model=args.bert_model,
                               epochs=args.epochs, batchsize=args.batchsize, learning_rate=args.lr,
                               max_length=args.max_length, seed=seed,
                               conll_dir=str(CV_DIR / f"fold{fold}"), model_dir=str(model_dir),
                               result_dir=str(OUT_DIR / "train_logs"))
        component = load_component(task, str(model_dir), "local", arch, args.device, args.max_length)
        items = prediction_inputs(fold_test_records(fold), task)
        preds, n_truncated = run_predictions(task, component, items, args.batch_size)
        write_atomic(pred_path, {"system": system, "source": "local", "task": task, "arch": arch,
                                 "train_variant": variant, "fold": fold, "seed": seed,
                                 "truncated": n_truncated, "items": preds})
        del component
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if not args.keep_models:
            shutil.rmtree(model_dir, ignore_errors=True)


def cmd_dneg(args):
    import torch
    from dneg_local.evaluation import load_component

    meta = load_folds()
    records = [r for f in meta["folds"] for r in fold_test_records(f["fold"])]
    for repo in dneg_repos(args):
        task = "cue" if repo.split("/")[-1].startswith("cue") else "scope"
        arch = "gat" if "-gat-" in repo else "plain"
        pred_path = dneg_pred_path(repo)
        if pred_path.exists() and not args.overwrite:
            print(f"skip {repo} (predictions exist)")
            continue
        print(f"=== {repo} ===")
        component = load_component(task, repo, "dneg", arch, args.device, args.max_length)
        preds, n_truncated = run_predictions(task, component, prediction_inputs(records, task), args.batch_size)
        write_atomic(pred_path, {"system": repo, "source": "dneg", "task": task, "arch": arch,
                                 "train_variant": repo.rsplit("-de-", 1)[-1], "fold": None, "seed": 0,
                                 "truncated": n_truncated, "items": preds})
        del component
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------
# parallel runner
# ----------------------------------------------------------------------------------------------

# relative run time, used to start the longest jobs first (measured on one GPU, one job at a time)
def job_cost(kind, task=None, variant=None, arch=None):
    if kind == "dneg":
        return 1.0
    base = 5.0 if task == "cue" else 1.5
    return base * (2.0 if variant == "annotators_all" else 1.0) * (1.1 if arch == "gat" else 1.0)


def visible_gpus(requested):
    """GPU ids this process may use: from CUDA_VISIBLE_DEVICES (set by Slurm) or all devices."""
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env:
        ids = [g for g in env.split(",") if g.strip()]
    else:
        import torch
        ids = [str(i) for i in range(torch.cuda.device_count())]
    if not ids:
        raise SystemExit("no GPU visible")
    return ids[:requested] if requested else ids


def prefetch(args, repos):
    """Download everything once, before workers start, then run the workers offline (no download races)."""
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer

    bases = {args.bert_model}
    for repo in repos:
        path = snapshot_download(repo)
        config = Path(path) / "config.json"
        if config.exists():
            cfg = json.loads(config.read_text())
            bases |= {cfg[k] for k in ("bert_id", "_name_or_path", "bert_model") if isinstance(cfg.get(k), str)
                      and "/" in cfg[k] and not os.path.exists(cfg[k])}
    for base in sorted(bases):
        try:
            snapshot_download(base)
            AutoConfig.from_pretrained(base, trust_remote_code=True)  # caches the remote modelling code
            AutoTokenizer.from_pretrained(base, trust_remote_code=True)
        except Exception as error:  # a name that is not a hub repo
            print(f"prefetch: skipped {base}: {error}")
    import spacy
    spacy.load("de_core_news_sm")


def _run_job(job, gpu_slots, threads, log_dir):
    """One run in a fresh worker process (multiprocessing, spawn): take a free GPU slot, bind the
    process to that GPU before torch is imported, send all output to the job's log, give the slot back."""
    import time
    import traceback

    gpu = gpu_slots.get()
    started = time.time()
    try:
        os.environ.update({"CUDA_VISIBLE_DEVICES": gpu, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                           "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": str(threads),
                           "MKL_NUM_THREADS": str(threads)})
        with open(log_dir / f"{job['name']}.log", "w") as log:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(log.fileno(), 1)  # also catches output of C extensions and warnings
            os.dup2(log.fileno(), 2)
            try:
                args = build_parser().parse_args(job["argv"])
                {"train": cmd_train, "dneg": cmd_dneg}[args.command](args)
                ok = True
            except BaseException:
                traceback.print_exc()
                ok = False
            sys.stdout.flush()
            sys.stderr.flush()
        return job["name"], gpu, ok, (time.time() - started) / 60
    finally:
        gpu_slots.put(gpu)


def cmd_run(args):
    """Run D-NEG prediction and CV training in parallel inside one process tree (Python
    multiprocessing): JOBS_PER_GPU worker processes per visible GPU, one fresh process per run,
    so GPU memory is fully released between runs. Then the report."""
    import multiprocessing as mp
    import time
    from concurrent.futures import ProcessPoolExecutor, as_completed

    gpus = visible_gpus(args.gpus)
    n_workers = len(gpus) * args.jobs_per_gpu
    cpus = len(os.sched_getaffinity(0))
    threads = max(1, cpus // n_workers)

    jobs = []
    repos = [] if args.skip_dneg else dneg_repos(args)
    for repo in repos:
        if not dneg_pred_path(repo).exists():
            jobs.append({"name": repo.replace("/", "_"), "cost": job_cost("dneg"),
                         "argv": ["dneg", "--dneg", repo, "--max-length", str(args.max_length)]})
    if not args.skip_train:
        for seed, fold, task, variant, arch in plan_train_jobs(args):
            if local_pred_path(task, arch, variant, args.bert_model, fold, seed).exists():
                continue
            jobs.append({"name": f"{task}_{arch}_{variant}_f{fold}_s{seed}",
                         "cost": job_cost("train", task, variant, arch),
                         "argv": ["train", "--task", task, "--arch", arch, "--variants", variant,
                                  "--folds", str(fold), "--seeds", str(seed), "--bert-model", args.bert_model,
                                  "--epochs", str(args.epochs), "--batchsize", str(args.batchsize),
                                  "--lr", str(args.lr), "--max-length", str(args.max_length)]
                                 + (["--keep-models"] if args.keep_models else [])})
    jobs.sort(key=lambda j: -j["cost"])  # longest first: the last jobs to finish are short ones
    print(f"{len(jobs)} jobs to run on GPUs {gpus}, {args.jobs_per_gpu} per GPU "
          f"({n_workers} worker processes, {threads} CPU threads each)", flush=True)
    if args.dry_run:
        for j in jobs:
            print("  ", j["name"])
        return
    if jobs and os.environ.get("HF_HUB_OFFLINE") != "1":
        prefetch(args, repos)  # download once, the workers run offline

    log_dir = OUT_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    if jobs:
        ctx = mp.get_context("spawn")  # CUDA cannot be used in forked processes
        manager = ctx.Manager()
        gpu_slots = manager.Queue()
        for gpu in gpus:
            for _ in range(args.jobs_per_gpu):
                gpu_slots.put(gpu)
        start = time.time()
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx, max_tasks_per_child=1) as pool:
            futures = {pool.submit(_run_job, job, gpu_slots, threads, log_dir): job["name"] for job in jobs}
            for done, future in enumerate(as_completed(futures), 1):
                try:
                    name, gpu, ok, minutes = future.result()
                except Exception as error:  # the worker process itself died (e.g. killed for memory)
                    name, gpu, ok, minutes = futures[future], "?", False, 0.0
                    print(f"worker for {name} crashed: {error!r}", flush=True)
                if not ok:
                    failed.append(name)
                print(f"[{done}/{len(jobs)}] {'ok' if ok else 'FAILED'} {name} (gpu {gpu}, {minutes:.1f} min; "
                      f"{(time.time() - start) / 60:.0f} min total)", flush=True)
        manager.shutdown()

    if failed:
        print(f"{len(failed)} jobs failed (logs in {log_dir}): {', '.join(failed)}")
        print("rerun the same command to retry them; finished jobs are skipped")
    if not args.no_report:
        cmd_report(argparse.Namespace(sample=args.sample, bootstrap=args.bootstrap, bootstrap_seed=0))
    if failed:
        sys.exit(1)


# ----------------------------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------------------------

class Gold:
    """All test gold of the CV, keyed per sentence, with the interview of every sentence."""

    def __init__(self, sample_path):
        meta = load_folds()
        interview_of = {r["item_uuid"]: r["interview_id"] for r in read_sample(sample_path)}
        self.records = {r["sentence_id"]: r for f in meta["folds"] for r in fold_test_records(f["fold"])}
        self.interviews = sorted({interview_of[s] for s in self.records}, key=int)
        self.iv_index = {sid: self.interviews.index(interview_of[sid]) for sid in self.records}
        self.annotators = {sid: annotator_groups(r) for sid, r in self.records.items()}
        self.n_folds = len(meta["folds"])

    def cue_gold(self, name, rec):
        return set(rec["cue_union_indices"] if name == "reference" else rec["cue_unanimous_indices"])


def counts_add(row, pred, gold, length=None):
    tp, fp, fn = len(pred & gold), len(pred - gold), len(gold - pred)
    row[0] += tp
    row[1] += fp
    row[2] += fn
    row[3] += pred == gold
    row[4] += 1


def new_counts(n):
    import numpy as np
    return np.zeros((n, 5), dtype=float)  # tp, fp, fn, exact, units per interview


def metrics_from(c):
    tp, fp, fn, exact, units = c
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "exact_match": exact / units if units else 0.0, "units": int(units), "gold_positives": int(tp + fn)}


def score_run(gold, task, preds):
    """{gold_name: counts per interview} for one run (all folds of one seed)."""
    n = len(gold.interviews)
    out = {}
    if task == "cue":
        by_sid = {p["sentence_id"]: set(p["pred"]) for p in preds}
        for name in CUE_GOLDS + ("annotators",):
            out[name] = new_counts(n)
        for sid, rec in gold.records.items():
            pred, iv = by_sid[sid], gold.iv_index[sid]
            for name in CUE_GOLDS:
                counts_add(out[name][iv], pred, gold.cue_gold(name, rec))
            for groups in gold.annotators[sid].values():
                counts_add(out["annotators"][iv], pred, {i for cue, _ in groups for i in cue})
        return out
    by_key = {(p["sentence_id"], tuple(p["cue"])): set(p["pred"]) for p in preds}
    for name in SCOPE_GOLDS + ("annotators",):
        out[name] = new_counts(n)
    for sid, rec in gold.records.items():
        iv = gold.iv_index[sid]
        for g in rec["groups"]:
            cue = tuple(g["cue_indices"])
            pred = by_key[(sid, cue)] - set(cue)
            for name, scope in consolidated_scopes(g).items():
                counts_add(out[name][iv], pred, scope - set(cue))
        for groups in gold.annotators[sid].values():
            for cue, scope in groups:
                counts_add(out["annotators"][iv], by_key[(sid, cue)] - set(cue), scope - set(cue))
    return out


def human_counts(gold, task):
    """Annotator-vs-annotator (both directions) and annotator-vs-consolidated counts."""
    n = len(gold.interviews)
    pair, vs_ref = new_counts(n), {name: new_counts(n) for name in (CUE_GOLDS if task == "cue" else SCOPE_GOLDS)}
    matched = total = 0
    for sid, rec in gold.records.items():
        iv, anns = gold.iv_index[sid], gold.annotators[sid]
        if task == "cue":
            cues = {a: {i for cue, _ in g for i in cue} for a, g in anns.items()}
            for a in cues:
                for b in cues:
                    if a != b:
                        counts_add(pair[iv], cues[a], cues[b])
                for name in CUE_GOLDS:
                    counts_add(vs_ref[name][iv], cues[a], gold.cue_gold(name, rec))
            continue
        for a in anns:
            for b in anns:
                if a == b:
                    continue
                b_scopes = {cue: scope for cue, scope in anns[b]}
                for cue, scope in anns[a]:
                    total += 1
                    if cue in b_scopes:
                        matched += 1
                        counts_add(pair[iv], scope - set(cue), b_scopes[cue] - set(cue))
            a_scopes = {cue: scope for cue, scope in anns[a]}
            for g in rec["groups"]:
                cue = tuple(g["cue_indices"])
                if cue in a_scopes:
                    for name, scope in consolidated_scopes(g).items():
                        counts_add(vs_ref[name][iv], a_scopes[cue] - set(cue), scope - set(cue))
    extra = {"scope_groups_with_exactly_matching_cue": matched, "scope_groups_compared": total} if task == "scope" else {}
    return pair, vs_ref, extra


def bootstrap_f1(count_runs, weights):
    """count_runs: [counts (n_iv, 5)] per seed; weights (B, n_iv) -> F1 per replicate, mean over seeds."""
    import numpy as np
    f1s = []
    for c in count_runs:
        s = weights @ c
        tp, fp, fn = s[:, 0], s[:, 1], s[:, 2]
        denom = 2 * tp + fp + fn
        f1s.append(np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0))
    return np.mean(f1s, axis=0)


def summarise(count_runs, weights):
    import numpy as np
    per_seed = [metrics_from(c.sum(axis=0)) for c in count_runs]
    row = {}
    for m in METRICS:
        values = np.array([s[m] for s in per_seed])
        row[f"{m}_mean"] = float(values.mean())
        row[f"{m}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    boot = bootstrap_f1(count_runs, weights)
    row["f1_ci_low"], row["f1_ci_high"] = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
    row["n_seeds"] = len(count_runs)
    row["units"], row["gold_positives"] = per_seed[0]["units"], per_seed[0]["gold_positives"]
    return row, boot


def holm(family):
    """Holm-Bonferroni adjusted p-values (key p_holm) within one family of comparisons."""
    order = sorted(range(len(family)), key=lambda i: family[i]["p_value"])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(family) - rank) * family[i]["p_value"]))
        family[i]["p_holm"] = running


def paired(boot_a, point_a, boot_b, point_b):
    import numpy as np
    diff = boot_a - boot_b
    p = 2 * min(float(np.mean(diff <= 0)), float(np.mean(diff >= 0)))
    low, high = np.percentile(diff, [2.5, 97.5])
    return {"f1_diff": point_a - point_b, "ci_low": float(low), "ci_high": float(high), "p_value": min(p, 1.0)}


def load_runs(gold):
    """{system: {"meta": ..., "runs": {seed: [items]}}}; local runs are complete only with all folds."""
    systems = {}
    for path in sorted(PRED_DIR.glob("*/*/*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        entry = systems.setdefault(data["system"], {"meta": {k: data[k] for k in ("system", "source", "task", "arch",
                                                                                  "train_variant")},
                                                    "runs": defaultdict(list), "folds": defaultdict(set)})
        entry["runs"][data["seed"]].extend(data["items"])
        entry["folds"][data["seed"]].add(data["fold"])
    for name, entry in list(systems.items()):
        complete = {seed: items for seed, items in entry["runs"].items()
                    if entry["meta"]["source"] == "dneg" or len(entry["folds"][seed]) == gold.n_folds}
        missing = sorted(set(entry["runs"]) - set(complete))
        if missing:
            print(f"note: {name}: seeds {missing} skipped (not all {gold.n_folds} folds predicted yet)")
        if not complete:
            del systems[name]
        else:
            entry["runs"] = complete
    return systems


def consolidation_section(task, table, comparisons):
    """Strategy x gold matrix per architecture, plus each strategy vs the reference strategy."""
    local = [r for r in table if r["task"] == task and r["source"] == "local"]
    if not local:
        return []
    golds = ["annotators"] + [g for g in (CUE_GOLDS if task == "cue" else SCOPE_GOLDS)]
    head = {"annotators": "individual annotators", "reference": "reference gold",
            "baseline_cue_unanimous": "unanimous gold", "baseline_scope_union": "union gold",
            "baseline_scope_intersection": "intersection gold"}
    out = ["\n### consolidation strategies\n",
           "Rows: how the training labels were built. Columns: gold used for scoring (F1, pooled CV). "
           "Scoring against a consolidated gold favours training on the same consolidation, so the "
           "consolidation-free column (individual annotators) is the main criterion. "
           "Δ: F1 difference against the reference strategy on that column, with 95% interview-bootstrap "
           "CI and Holm-adjusted p (per architecture and gold).\n"]
    for arch in sorted({r["arch"] for r in local}):
        cell = {(r["train_consolidation"], r["gold"]): r for r in local if r["arch"] == arch}
        comp = {(c["a_strategy"], c["gold"]): c for c in comparisons
                if c["kind"] == "consolidation" and c["task"] == task and c.get("arch") == arch}
        strategies = [v for v in (CUE_TRAIN_VARIANTS if task == "cue" else SCOPE_TRAIN_VARIANTS)
                      if any(k[0] == v for k in cell)]
        out.append(f"\n**{arch}**\n")
        out.append("| training labels | " + " | ".join(head[g] for g in golds) + " |")
        out.append("|---|" + "---|" * len(golds))
        for v in strategies:
            cells = []
            for g in golds:
                r = cell.get((v, g))
                if r is None:
                    cells.append("–")
                    continue
                text = fmt(r)
                c = comp.get((v, g))
                if c:
                    text += f"<br>Δ {c['f1_diff']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}], p={c['p_holm']:.3f}"
                cells.append(text)
            out.append(f"| {STRATEGY_LABELS[v][task]} | " + " | ".join(cells) + " |")
    return out


def fmt(row, m="f1"):
    s = f"{row[f'{m}_mean']:.3f}"
    if row.get("n_seeds", 1) > 1:
        s += f" ± {row[f'{m}_std']:.3f}"
    return s


def cmd_report(args):
    import numpy as np

    gold = Gold(args.sample)
    rng = np.random.default_rng(args.bootstrap_seed)
    n_iv = len(gold.interviews)
    weights = rng.multinomial(n_iv, [1 / n_iv] * n_iv, size=args.bootstrap).astype(float)
    systems = load_runs(gold)
    if not systems:
        raise SystemExit("no predictions yet: run `train` and/or `dneg` first")

    table, boots = [], {}
    for name, entry in systems.items():
        meta = entry["meta"]
        scored = [score_run(gold, meta["task"], items) for items in entry["runs"].values()]
        for gold_name in scored[0]:
            row, boot = summarise([s[gold_name] for s in scored], weights)
            domain = "in-domain (CV)" if meta["source"] == "local" else f"D-NEG: {meta['train_variant']}"
            table.append({"task": meta["task"], "system": name, "source": meta["source"], "arch": meta["arch"],
                          "training_data": domain,
                          "train_consolidation": meta["train_variant"] if meta["source"] == "local" else "",
                          "gold": gold_name, **row})
            boots[(name, gold_name)] = (boot, row["f1_mean"])

    humans = {}
    for task in ("cue", "scope"):
        pair, vs_ref, extra = human_counts(gold, task)
        row, boot = summarise([pair], weights)
        humans[task] = {"annotator_vs_annotator": row, **extra,
                        "annotator_vs_consolidated_(self-included)": {k: summarise([v], weights)[0]
                                                                      for k, v in vs_ref.items()}}
        boots[(f"human:{task}", "annotators")] = (boot, row["f1_mean"])

    comparisons = []
    for task in ("cue", "scope"):
        rows = [r for r in table if r["task"] == task]
        for gold_name in sorted({r["gold"] for r in rows}):
            ranked = sorted((r for r in rows if r["gold"] == gold_name), key=lambda r: -r["f1_mean"])
            if not ranked:
                continue
            best = ranked[0]
            for other in ranked[1:]:
                comparisons.append({"task": task, "gold": gold_name, "a": best["system"], "b": other["system"],
                                    "kind": "best_vs_other",
                                    **paired(*boots[(best["system"], gold_name)], *boots[(other["system"], gold_name)])})
            if gold_name == "annotators":
                for r in ranked:
                    comparisons.append({"task": task, "gold": "annotators", "a": r["system"], "b": f"human:{task}",
                                        "kind": "model_vs_human_agreement",
                                        **paired(*boots[(r["system"], "annotators")], *boots[(f"human:{task}", "annotators")])})
        # consolidation strategies: same task/arch, different training labels, judged by every gold
        local = [r for r in rows if r["source"] == "local"]
        for arch in sorted({r["arch"] for r in local}):
            for gold_name in sorted({r["gold"] for r in local}):
                by_variant = {r["train_consolidation"]: r for r in local if r["arch"] == arch and r["gold"] == gold_name}
                if "reference" not in by_variant:
                    continue
                base = by_variant["reference"]
                family = []
                for variant, a in sorted(by_variant.items()):
                    if variant == "reference":
                        continue
                    family.append({"task": task, "arch": arch, "gold": gold_name, "a": a["system"], "b": base["system"],
                                   "a_strategy": variant, "b_strategy": "reference", "kind": "consolidation",
                                   **paired(*boots[(a["system"], gold_name)], *boots[(base["system"], gold_name)])})
                holm(family)
                comparisons += family

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {"interviews": gold.interviews, "sentences": len(gold.records), "folds": gold.n_folds,
              "bootstrap": {"unit": "interview", "replicates": args.bootstrap, "seed": args.bootstrap_seed},
              "test_units": {t: {"sentences": len(gold.records),
                                 "consolidated_scope_groups": sum(len(r["groups"]) for r in gold.records.values())}
                             for t in ("cue", "scope")},
              "table": table, "human_agreement": humans, "comparisons": comparisons}
    (OUT_DIR / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with open(OUT_DIR / "table.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        writer.writeheader()
        writer.writerows(sorted(table, key=lambda r: (r["task"], r["gold"], -r["f1_mean"])))
    with open(OUT_DIR / "comparisons.csv", "w", newline="", encoding="utf-8") as f:
        fields = list(dict.fromkeys(k for c in comparisons for k in c)) or ["task"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(comparisons)

    lines = [f"# Negation CV report\n",
             f"{len(gold.records)} test sentences from {len(gold.interviews)} interviews, {gold.n_folds} folds, "
             f"{report['test_units']['scope']['consolidated_scope_groups']} consolidated scope groups. "
             f"F1 is pooled over all folds (micro, word level); ± is std over seeds; "
             f"[CI] is a 95% interview-level bootstrap interval ({args.bootstrap} replicates).\n"]
    for task in ("cue", "scope"):
        h = humans[task]["annotator_vs_annotator"]
        lines.append(f"\n## {task.upper()}\n")
        note = (f" (on {humans[task]['scope_groups_with_exactly_matching_cue']}/{humans[task]['scope_groups_compared']}"
                f" annotator groups whose cue the other annotator marked identically)") if task == "scope" else ""
        lines.append(f"Human agreement, annotator vs annotator: F1 {h['f1_mean']:.3f} "
                     f"[{h['f1_ci_low']:.3f}, {h['f1_ci_high']:.3f}], exact {h['exact_match_mean']:.3f}{note}\n")
        golds = sorted({r["gold"] for r in table if r["task"] == task}, key=lambda g: (g != "reference", g))
        for gold_name in golds:
            rows = sorted((r for r in table if r["task"] == task and r["gold"] == gold_name), key=lambda r: -r["f1_mean"])
            label = "individual annotators (consolidation-free)" if gold_name == "annotators" else gold_name
            lines.append(f"\n### gold: {label}\n")
            lines.append("| system | training data | P | R | F1 | 95% CI | exact |")
            lines.append("|---|---|---|---|---|---|---|")
            for r in rows:
                lines.append(f"| {r['system']} | {r['training_data']} | {fmt(r, 'precision')} | {fmt(r, 'recall')} | "
                             f"{fmt(r)} | [{r['f1_ci_low']:.3f}, {r['f1_ci_high']:.3f}] | {fmt(r, 'exact_match')} |")
        lines += consolidation_section(task, table, comparisons)
    (OUT_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n-> {OUT_DIR}/report.md, report.json, table.csv, comparisons.csv")


# ----------------------------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("folds", help="assign interviews to folds and aggregate the annotations per fold")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--n-val", type=int, default=3, help="validation interviews per fold (taken from training)")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--sample", type=Path, default=DATA / "neg_samples/neg_anno_sample.csv")
    p.add_argument("--reference", type=Path, default=DATA / "neg_annotations/aggregated/reference.jsonl",
                   help="only used to balance negation counts over folds")
    p.add_argument("--database", type=Path, default=DATA / "neg_annotations/annotations.sqlite")
    p.add_argument("--include-garbled", action="store_true")
    p.add_argument("--prior-strength", type=float, default=10.0)

    p = sub.add_parser("train", help="train and predict every fold")
    p.add_argument("--task", nargs="+", choices=["cue", "scope"], default=["cue", "scope"])
    p.add_argument("--arch", nargs="+", choices=["plain", "gat"], default=["plain", "gat"])
    p.add_argument("--variants", nargs="+", help="consolidation variants to train on (default: all for the task)")
    p.add_argument("--folds", nargs="+", type=int)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--bert-model", default="EuroBERT/EuroBERT-210m")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batchsize", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=16, help="prediction batch size")
    p.add_argument("--device")
    p.add_argument("--keep-models", action="store_true")

    p = sub.add_parser("dneg", help="predict all CV test data with the published D-NEG models")
    p.add_argument("--dneg", nargs="+", metavar="HUB_REPO")
    p.add_argument("--datasets", nargs="+", choices=DNEG_DATASETS, default=list(DNEG_DATASETS))
    p.add_argument("--task", nargs="+", choices=["cue", "scope"], default=["cue", "scope"])
    p.add_argument("--arch", nargs="+", choices=["plain", "gat"], default=["plain", "gat"])
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device")
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("run", help="dneg + train as parallel jobs on all visible GPUs, then report")
    p.add_argument("--gpus", type=int, help="use at most this many of the visible GPUs (default: all)")
    p.add_argument("--jobs-per-gpu", type=int, default=4, help="concurrent jobs sharing one GPU")
    p.add_argument("--task", nargs="+", choices=["cue", "scope"], default=["cue", "scope"])
    p.add_argument("--arch", nargs="+", choices=["plain", "gat"], default=["plain", "gat"])
    p.add_argument("--variants", nargs="+")
    p.add_argument("--folds", nargs="+", type=int)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--dneg", nargs="+", metavar="HUB_REPO")
    p.add_argument("--datasets", nargs="+", choices=DNEG_DATASETS, default=list(DNEG_DATASETS))
    p.add_argument("--skip-dneg", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--bert-model", default="EuroBERT/EuroBERT-210m")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batchsize", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--keep-models", action="store_true")
    p.add_argument("--no-report", action="store_true")
    p.add_argument("--sample", type=Path, default=DATA / "neg_samples/neg_anno_sample.csv")
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--dry-run", action="store_true", help="list the jobs that would run")

    p = sub.add_parser("prefetch", help="download all models (run on a login node if compute nodes are offline)")
    p.add_argument("--bert-model", default="EuroBERT/EuroBERT-210m")
    p.add_argument("--dneg", nargs="+", metavar="HUB_REPO")
    p.add_argument("--datasets", nargs="+", choices=DNEG_DATASETS, default=list(DNEG_DATASETS))
    p.add_argument("--task", nargs="+", choices=["cue", "scope"], default=["cue", "scope"])
    p.add_argument("--arch", nargs="+", choices=["plain", "gat"], default=["plain", "gat"])

    p = sub.add_parser("report", help="pooled CV tables, human agreement, bootstrap tests")
    p.add_argument("--sample", type=Path, default=DATA / "neg_samples/neg_anno_sample.csv")
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--bootstrap-seed", type=int, default=0)

    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    {"folds": cmd_folds, "train": cmd_train, "dneg": cmd_dneg, "run": cmd_run, "report": cmd_report,
     "prefetch": lambda a: prefetch(a, dneg_repos(a))}[args.command](args)

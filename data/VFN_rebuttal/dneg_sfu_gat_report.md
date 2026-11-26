# D-NEG (SFU, GAT) on four interviews: negation cue and scope detection

## What was done

- **Data:** all annotated sentences of interviews **2, 14, 15 and 36**: 210 sentences (52/53 per
  interview) with 48 consolidated negations. Every sentence was annotated independently by
  two of three annotators (cue and scope).
- **Models:** the published German D-NEG models trained on the SFU Review corpus, graph
  attention (GAT) variant: `D-NEG/cue-gat-de-sfu` and `D-NEG/scope-gat-de-sfu`. They were used
  as published, without training on our data (out-of-domain).
- **Cue detection:** predicts the negation cue words of every sentence.
- **Scope detection:** predicts the scope of each negation, given its gold cue. It is run with
  each annotator's own cues and scored against that annotator's scope; cue words are never
  counted as scope.
- **Gold:** both existing annotations of every sentence, each annotator separately and pooled.
  This needs no consolidation and is directly comparable with the agreement between the two
  annotators (the upper bound). For reference, scores against the consolidated gold are also
  given (cue: union of both annotators, scope: Dawid–Skene).
- **Metrics:** word-level micro precision, recall and F1; exact match = share of sentences
  (cue) or negations (scope) predicted completely correctly. 95% CIs from 5000 bootstrap
  replicates over sentences.
- **Seeds:** none, because inference with a fixed published model is deterministic. Two
  repeated runs gave byte-identical predictions.
- Script: `psrc/dneg_sfu_eval.py 36 14 2 15`; raw output in `dneg_sfu_gat/` (`report.md`,
  `metrics.json`, per-sentence `predictions.jsonl`).

## Results

### Cue detection

| gold | P | R | F1 | 95% CI | exact match |
|---|---|---|---|---|---|
| **individual annotators (pooled)** | 0.903 | 0.730 | **0.807** | [0.711, 0.887] | 0.931 |
| annotator A | 0.893 | 0.781 | 0.833 | [0.706, 0.929] | 0.930 |
| annotator B | 1.000 | 0.724 | 0.840 | [0.718, 0.933] | 0.946 |
| annotator C | 0.826 | 0.679 | 0.745 | [0.564, 0.873] | 0.915 |
| consolidated gold (union) | 1.000 | 0.720 | 0.837 | [0.750, 0.907] | 0.933 |
| *human agreement (annotator vs. annotator)* | 0.876 | 0.876 | *0.876* | [0.806, 0.938] | 0.948 |

### Scope detection (gold cues given)

| gold | P | R | F1 | 95% CI | exact match |
|---|---|---|---|---|---|
| **individual annotators (pooled)** | 0.608 | 0.373 | **0.463** | [0.332, 0.588] | 0.161 |
| annotator A | 0.564 | 0.370 | 0.447 | [0.292, 0.592] | 0.125 |
| annotator B | 0.840 | 0.404 | 0.545 | [0.365, 0.700] | 0.222 |
| annotator C | 0.493 | 0.347 | 0.407 | [0.250, 0.578] | 0.143 |
| consolidated gold (Dawid–Skene) | 0.583 | 0.362 | 0.447 | [0.325, 0.568] | 0.167 |
| *human agreement (annotator vs. annotator)* | 0.897 | 0.897 | *0.897* | [0.804, 0.981] | 0.784 |

Human scope agreement covers the 74 of 87 annotated negations where both annotators marked the
identical cue. Annotators are pseudonymised; each annotated a different subset of the sentences.

## Summary

- **Cues:** the out-of-domain SFU model reaches F1 0.807, against 0.876 human agreement on the
  same sentences. Its precision is high (0.90) but it misses about a quarter of the cues
  annotators marked (recall 0.73).
- **Scopes:** much weaker. F1 is 0.463 against 0.897 human agreement, and only 16% of the
  negations get exactly the right scope. The model marks scopes far too short (recall 0.37),
  so negation scopes in spoken interview German differ clearly from SFU product reviews.
- These four interviews are representative of the full annotated set. On all 27 interviews
  the same models score cue 0.813 and scope 0.469 (individual annotators). In comparison, the
  same architecture trained in-domain (5-fold interview-grouped cross-validation, EuroBERT-210m)
  reaches cue 0.880 and scope 0.785 (see `data/RESULTS/CV/RESULTS.md`).

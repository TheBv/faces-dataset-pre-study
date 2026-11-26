# Negation detection: cross-validation results

Slurm job 583790 (1 node, 2 × H100, 128 min): all 354 runs finished OK. Generated from
`data/RESULTS/CV/` (`report.md`, `report.json`, `table.csv`, `comparisons.csv`); `report.md` has
every table, including the scores against the union/intersection/unanimous golds.

## Setup

| | |
|---|---|
| Data | all existing annotations, no new ones: 1422 sentences from 27 interviews, 2 of 3 annotators per sentence, 342 consolidated negation (scope) groups |
| Split | 5-fold cross-validation grouped by interview (5–6 test interviews per fold, 3 validation interviews taken from training), so every sentence is tested exactly once (342 test groups instead of 37 in the old fixed split) |
| Consolidation | Dawid–Skene is refitted per fold on the training interviews only |
| In-domain models | EuroBERT-210m, plain token classifier and GAT (dependency graph), 10 epochs, 3 seeds (42, 43, 44); 5 cue and 6 scope label strategies → 330 training runs |
| Out-of-domain | the 24 published German D-NEG models (6 datasets × cue/scope × plain/GAT), predictions only |
| Scope | predicted with the gold cue given; cue tokens are excluded from gold and prediction |
| Main criterion | **individual annotators**: every annotator's own annotation is a gold, so the score needs no consolidation and is directly comparable with annotator-vs-annotator agreement |
| Statistics | word-level micro F1 pooled over all folds; ± = std over the 3 seeds; 95% CI = bootstrap over interviews (5000 replicates); paired bootstrap tests, Holm-corrected within each family |

## Main findings

1. **Cue detection reaches human level.** The best in-domain model (GAT, all annotations) scores
   F1 0.880 against individual annotators; annotators agree with each other at 0.871. Difference
   +0.010 [−0.011, +0.031], p = 0.36. Every in-domain model is within the human CI.
2. **Scope detection is still clearly below human level.** Best model 0.785 vs. human agreement
   0.863: −0.077 [−0.113, −0.040], p < 0.001.
3. **In-domain training beats every D-NEG model.** Cue: best D-NEG (plain · socc) 0.842, 0.038
   below the best in-domain model [+0.015, +0.065], and the closest D-NEG model to human
   agreement, though still below it (−0.028, p = 0.048). Scope: best D-NEG (GAT · dt_neg) 0.692, 0.093
   below [+0.069, +0.119]. Of the source corpora, socc/conan/sfu transfer best for cues and
   dt_neg/conan for scopes; the BioScope models transfer worst (low recall).
4. **Consolidating the annotations does not help.** Training on all annotations without
   consolidation (each annotator's version of a sentence as its own example) is the best or tied
   best strategy everywhere, and significantly better than Dawid–Skene for GAT scope (+0.033
   [+0.021, +0.045], p < 0.001). The consolidation methods themselves (Dawid–Skene, union,
   intersection) are interchangeable: no significant difference on the main criterion.
5. **Throwing away disputed data hurts.** Training only on items both annotators agree on costs
   0.08–0.09 F1 for scope (p < 0.001). For cues the losses are small: unanimous cues −0.02
   (p ≈ 0.07–0.08), agreed items −0.005 (n.s.).
6. **GAT vs. plain makes no significant difference** for the best systems (cue +0.002, p = 0.76;
   scope +0.008, p = 0.28).

## Human agreement (upper bound)

| task | annotator vs. annotator F1 | 95% CI | exact match |
|---|---|---|---|
| cue | 0.871 | [0.847, 0.895] | 0.949 |
| scope | 0.863 | [0.823, 0.900] | 0.693 |

Scope agreement is computed on the 508 of 602 annotator groups where both annotators marked the
identical cue (a scope can only be compared for the same cue).

## Consolidation strategies

F1 against the four golds (pooled CV, mean ± std over seeds). Δ = difference to the reference
strategy in the same column, with 95% interview-bootstrap CI and Holm-adjusted p (per
architecture and gold). Scoring against a consolidated gold favours training on that same
consolidation, so **individual annotators** is the column to read.

### Cue

**GAT**

| training labels | individual annotators | reference gold (union) | unanimous gold |
|---|---|---|---|
| union of cues (reference) | 0.874 ± 0.004 | 0.893 ± 0.002 | 0.849 ± 0.010 |
| unanimous cues | 0.855 ± 0.004<br>Δ −0.019 [−0.036, −0.003], p = 0.083 | 0.861 ± 0.007<br>Δ −0.033 [−0.054, −0.012], p = 0.011 | 0.847 ± 0.001<br>Δ −0.003 [−0.019, +0.014], p = 1.000 |
| no consolidation: all annotations | **0.880 ± 0.004**<br>Δ +0.006 [−0.004, +0.017], p = 0.701 | **0.900 ± 0.009**<br>Δ +0.007 [−0.006, +0.020], p = 0.298 | **0.853 ± 0.001**<br>Δ +0.004 [−0.005, +0.014], p = 1.000 |
| no consolidation: one random annotator | 0.868 ± 0.002<br>Δ −0.007 [−0.017, +0.005], p = 0.701 | 0.882 ± 0.007<br>Δ −0.011 [−0.025, +0.002], p = 0.244 | 0.849 ± 0.005<br>Δ −0.000 [−0.014, +0.015], p = 1.000 |
| agreed items only | 0.870 ± 0.011<br>Δ −0.005 [−0.013, +0.005], p = 0.701 | 0.882 ± 0.011<br>Δ −0.012 [−0.024, +0.001], p = 0.244 | **0.853 ± 0.012**<br>Δ +0.004 [−0.007, +0.015], p = 1.000 |

**plain**

| training labels | individual annotators | reference gold (union) | unanimous gold |
|---|---|---|---|
| union of cues (reference) | 0.875 ± 0.002 | **0.902 ± 0.002** | 0.841 ± 0.002 |
| unanimous cues | 0.855 ± 0.005<br>Δ −0.020 [−0.038, −0.003], p = 0.070 | 0.863 ± 0.005<br>Δ −0.039 [−0.062, −0.020], p < 0.001 | 0.843 ± 0.006<br>Δ +0.002 [−0.017, +0.020], p = 0.833 |
| no consolidation: all annotations | **0.878 ± 0.004**<br>Δ +0.003 [−0.006, +0.014], p = 1.000 | 0.897 ± 0.005<br>Δ −0.005 [−0.016, +0.005], p = 0.283 | 0.854 ± 0.003<br>Δ +0.013 [+0.001, +0.025], p = 0.117 |
| no consolidation: one random annotator | 0.873 ± 0.003<br>Δ −0.002 [−0.016, +0.012], p = 1.000 | 0.888 ± 0.006<br>Δ −0.014 [−0.031, +0.002], p = 0.167 | 0.854 ± 0.007<br>Δ +0.013 [−0.005, +0.029], p = 0.412 |
| agreed items only | 0.871 ± 0.008<br>Δ −0.004 [−0.020, +0.009], p = 1.000 | 0.882 ± 0.009<br>Δ −0.020 [−0.038, −0.005], p = 0.016 | **0.855 ± 0.009**<br>Δ +0.014 [−0.005, +0.030], p = 0.412 |

### Scope

**GAT**

| training labels | individual annotators | reference gold (Dawid–Skene) | union gold | intersection gold |
|---|---|---|---|---|
| Dawid–Skene (reference) | 0.753 ± 0.011 | 0.753 ± 0.009 | 0.745 ± 0.017 | 0.753 ± 0.005 |
| union of scopes | 0.757 ± 0.005<br>Δ +0.005 [−0.025, +0.033], p = 1.000 | 0.759 ± 0.002<br>Δ +0.006 [−0.025, +0.037], p = 1.000 | 0.756 ± 0.005<br>Δ +0.011 [−0.018, +0.039], p = 0.895 | 0.744 ± 0.002<br>Δ −0.009 [−0.042, +0.023], p = 1.000 |
| intersection of scopes | 0.749 ± 0.014<br>Δ −0.004 [−0.020, +0.013], p = 1.000 | 0.745 ± 0.016<br>Δ −0.008 [−0.027, +0.015], p = 1.000 | 0.726 ± 0.017<br>Δ −0.019 [−0.036, +0.000], p = 0.154 | 0.758 ± 0.011<br>Δ +0.006 [−0.014, +0.030], p = 1.000 |
| no consolidation: all annotations | **0.785 ± 0.007**<br>Δ +0.033 [+0.021, +0.045], p < 0.001 | **0.790 ± 0.004**<br>Δ +0.037 [+0.020, +0.057], p < 0.001 | **0.771 ± 0.009**<br>Δ +0.026 [+0.011, +0.041], p < 0.001 | **0.790 ± 0.006**<br>Δ +0.037 [+0.020, +0.057], p < 0.001 |
| no consolidation: one random annotator | 0.762 ± 0.016<br>Δ +0.010 [−0.003, +0.023], p = 0.401 | 0.760 ± 0.014<br>Δ +0.008 [−0.011, +0.027], p = 1.000 | 0.749 ± 0.014<br>Δ +0.004 [−0.013, +0.020], p = 0.895 | 0.767 ± 0.017<br>Δ +0.014 [−0.001, +0.033], p = 0.210 |
| agreed items only | 0.667 ± 0.020<br>Δ −0.086 [−0.107, −0.064], p < 0.001 | 0.663 ± 0.017<br>Δ −0.090 [−0.113, −0.065], p < 0.001 | 0.656 ± 0.018<br>Δ −0.089 [−0.113, −0.066], p < 0.001 | 0.670 ± 0.018<br>Δ −0.082 [−0.108, −0.054], p < 0.001 |

**plain**

| training labels | individual annotators | reference gold (Dawid–Skene) | union gold | intersection gold |
|---|---|---|---|---|
| Dawid–Skene (reference) | 0.773 ± 0.008 | 0.768 ± 0.003 | **0.765 ± 0.010** | 0.769 ± 0.001 |
| union of scopes | 0.761 ± 0.025<br>Δ −0.011 [−0.033, +0.010], p = 0.859 | 0.760 ± 0.022<br>Δ −0.008 [−0.029, +0.012], p = 1.000 | 0.762 ± 0.026<br>Δ −0.003 [−0.023, +0.016], p = 1.000 | 0.748 ± 0.023<br>Δ −0.020 [−0.047, +0.004], p = 0.299 |
| intersection of scopes | 0.764 ± 0.005<br>Δ −0.008 [−0.027, +0.011], p = 0.859 | 0.761 ± 0.004<br>Δ −0.007 [−0.028, +0.017], p = 1.000 | 0.743 ± 0.005<br>Δ −0.022 [−0.041, −0.004], p = 0.037 | 0.771 ± 0.005<br>Δ +0.002 [−0.023, +0.028], p = 1.000 |
| no consolidation: all annotations | **0.777 ± 0.009**<br>Δ +0.005 [−0.011, +0.020], p = 0.859 | **0.776 ± 0.006**<br>Δ +0.007 [−0.010, +0.027], p = 1.000 | **0.765 ± 0.007**<br>Δ +0.000 [−0.014, +0.014], p = 1.000 | **0.774 ± 0.014**<br>Δ +0.006 [−0.015, +0.028], p = 1.000 |
| no consolidation: one random annotator | 0.720 ± 0.057<br>Δ −0.053 [−0.091, −0.020], p = 0.003 | 0.712 ± 0.059<br>Δ −0.056 [−0.099, −0.020], p = 0.014 | 0.708 ± 0.053<br>Δ −0.057 [−0.094, −0.025], p < 0.001 | 0.719 ± 0.062<br>Δ −0.050 [−0.093, −0.012], p = 0.040 |
| agreed items only | 0.694 ± 0.006<br>Δ −0.079 [−0.100, −0.059], p < 0.001 | 0.691 ± 0.009<br>Δ −0.077 [−0.096, −0.058], p < 0.001 | 0.676 ± 0.012<br>Δ −0.089 [−0.111, −0.069], p < 0.001 | 0.701 ± 0.012<br>Δ −0.068 [−0.090, −0.045], p < 0.001 |

The plain "one random annotator" row is pulled down by one failed run (see caveats); the GAT
model with the same labels is on par with the reference.

## All systems against individual annotators (main criterion)

In-domain rows: mean ± std over 3 seeds. D-NEG rows: one published model each, no seeds.

### Cue

| # | system | P | R | F1 | 95% CI | exact |
|---|---|---|---|---|---|---|
| – | *human: annotator vs. annotator* | *0.871* | *0.871* | *0.871* | *[0.847, 0.895]* | *0.949* |
| 1 | in-domain GAT · no consolidation: all annotations | 0.878 | 0.882 | **0.880 ± 0.004** | [0.863, 0.898] | 0.952 |
| 2 | in-domain plain · no consolidation: all annotations | 0.876 | 0.881 | 0.878 ± 0.004 | [0.860, 0.896] | 0.952 |
| 3 | in-domain plain · union of cues (reference) | 0.854 | 0.897 | 0.875 ± 0.002 | [0.856, 0.895] | 0.949 |
| 4 | in-domain GAT · union of cues (reference) | 0.864 | 0.886 | 0.874 ± 0.004 | [0.855, 0.893] | 0.949 |
| 5 | in-domain plain · no consolidation: one random annotator | 0.884 | 0.863 | 0.873 ± 0.003 | [0.855, 0.892] | 0.951 |
| 6 | in-domain plain · agreed items only | 0.894 | 0.850 | 0.871 ± 0.008 | [0.853, 0.890] | 0.949 |
| 7 | in-domain GAT · agreed items only | 0.881 | 0.859 | 0.870 ± 0.011 | [0.852, 0.888] | 0.948 |
| 8 | in-domain GAT · no consolidation: one random annotator | 0.873 | 0.862 | 0.868 ± 0.002 | [0.849, 0.887] | 0.947 |
| 9 | in-domain plain · unanimous cues | 0.909 | 0.807 | 0.855 ± 0.005 | [0.835, 0.875] | 0.946 |
| 10 | in-domain GAT · unanimous cues | 0.907 | 0.809 | 0.855 ± 0.004 | [0.834, 0.877] | 0.945 |
| 11 | D-NEG plain · socc | 0.934 | 0.766 | 0.842 | [0.815, 0.867] | 0.943 |
| 12 | D-NEG GAT · conan | 0.911 | 0.750 | 0.823 | [0.788, 0.853] | 0.938 |
| 13 | D-NEG GAT · sfu | 0.921 | 0.728 | 0.813 | [0.784, 0.842] | 0.935 |
| 14 | D-NEG plain · sfu | 0.919 | 0.691 | 0.789 | [0.755, 0.822] | 0.928 |
| 15 | D-NEG GAT · socc | 0.776 | 0.763 | 0.769 | [0.741, 0.796] | 0.912 |
| 16 | D-NEG plain · bioscope_abstracts | 0.908 | 0.584 | 0.711 | [0.661, 0.756] | 0.914 |
| 17 | D-NEG plain · conan | 0.700 | 0.718 | 0.709 | [0.664, 0.749] | 0.890 |
| 18 | D-NEG plain · dt_neg | 0.720 | 0.613 | 0.662 | [0.617, 0.705] | 0.887 |
| 19 | D-NEG GAT · bioscope_abstracts | 0.908 | 0.424 | 0.578 | [0.507, 0.641] | 0.885 |
| 20 | D-NEG plain · bioscope_full | 0.888 | 0.318 | 0.469 | [0.403, 0.533] | 0.872 |
| 21 | D-NEG GAT · bioscope_full | 0.886 | 0.248 | 0.388 | [0.314, 0.460] | 0.861 |
| 22 | D-NEG GAT · dt_neg ⚠ | 0.064 | 0.707 | 0.117 | [0.098, 0.136] | 0.367 |

### Scope

| # | system | P | R | F1 | 95% CI | exact |
|---|---|---|---|---|---|---|
| – | *human: annotator vs. annotator* | *0.863* | *0.863* | *0.863* | *[0.823, 0.900]* | *0.693* |
| 1 | in-domain GAT · no consolidation: all annotations | 0.813 | 0.759 | **0.785 ± 0.007** | [0.751, 0.816] | 0.498 |
| 2 | in-domain plain · no consolidation: all annotations | 0.791 | 0.765 | 0.777 ± 0.009 | [0.744, 0.809] | 0.478 |
| 3 | in-domain plain · Dawid–Skene (reference) | 0.800 | 0.748 | 0.773 ± 0.008 | [0.733, 0.810] | 0.456 |
| 4 | in-domain plain · intersection of scopes | 0.820 | 0.716 | 0.764 ± 0.005 | [0.731, 0.797] | 0.464 |
| 5 | in-domain GAT · no consolidation: one random annotator | 0.804 | 0.726 | 0.762 ± 0.016 | [0.728, 0.794] | 0.436 |
| 6 | in-domain plain · union of scopes | 0.736 | 0.788 | 0.761 ± 0.025 | [0.728, 0.793] | 0.425 |
| 7 | in-domain GAT · union of scopes | 0.741 | 0.776 | 0.757 ± 0.005 | [0.727, 0.787] | 0.427 |
| 8 | in-domain GAT · Dawid–Skene (reference) | 0.799 | 0.712 | 0.753 ± 0.011 | [0.715, 0.786] | 0.414 |
| 9 | in-domain GAT · intersection of scopes | 0.809 | 0.697 | 0.749 ± 0.014 | [0.713, 0.782] | 0.430 |
| 10 | in-domain plain · no consolidation: one random annotator ⚠ | 0.730 | 0.712 | 0.720 ± 0.057 | [0.674, 0.763] | 0.385 |
| 11 | in-domain plain · agreed items only | 0.775 | 0.630 | 0.694 ± 0.006 | [0.655, 0.728] | 0.391 |
| 12 | D-NEG GAT · dt_neg | 0.707 | 0.678 | 0.692 | [0.660, 0.721] | 0.304 |
| 13 | in-domain GAT · agreed items only | 0.748 | 0.603 | 0.667 ± 0.020 | [0.627, 0.703] | 0.346 |
| 14 | D-NEG plain · conan | 0.577 | 0.787 | 0.666 | [0.630, 0.696] | 0.253 |
| 15 | D-NEG plain · dt_neg | 0.732 | 0.586 | 0.651 | [0.614, 0.686] | 0.220 |
| 16 | D-NEG GAT · conan | 0.569 | 0.745 | 0.645 | [0.610, 0.678] | 0.271 |
| 17 | D-NEG plain · sfu | 0.719 | 0.534 | 0.613 | [0.570, 0.651] | 0.240 |
| 18 | D-NEG GAT · bioscope_abstracts | 0.640 | 0.583 | 0.610 | [0.574, 0.641] | 0.209 |
| 19 | D-NEG plain · bioscope_abstracts | 0.624 | 0.517 | 0.565 | [0.524, 0.604] | 0.243 |
| 20 | D-NEG GAT · socc | 0.570 | 0.450 | 0.503 | [0.466, 0.539] | 0.161 |
| 21 | D-NEG GAT · bioscope_full | 0.653 | 0.389 | 0.488 | [0.451, 0.522] | 0.130 |
| 22 | D-NEG GAT · sfu | 0.651 | 0.367 | 0.469 | [0.431, 0.504] | 0.164 |
| 23 | D-NEG plain · bioscope_full | 0.654 | 0.361 | 0.465 | [0.424, 0.503] | 0.156 |
| 24 | D-NEG plain · socc | 0.655 | 0.344 | 0.452 | [0.415, 0.485] | 0.150 |

## All systems against the consolidated reference gold

Cue reference = union of both annotators' cues; scope reference = Dawid–Skene. Biased towards
models trained on the same consolidation, reported for comparability with the earlier fixed split.

### Cue

| # | system | P | R | F1 | 95% CI | exact |
|---|---|---|---|---|---|---|
| 1 | in-domain plain · union of cues (reference) | 0.937 | 0.870 | **0.902 ± 0.002** | [0.880, 0.925] | 0.957 |
| 2 | in-domain GAT · no consolidation: all annotations | 0.957 | 0.850 | 0.900 ± 0.009 | [0.880, 0.921] | 0.958 |
| 3 | in-domain plain · no consolidation: all annotations | 0.953 | 0.847 | 0.897 ± 0.005 | [0.876, 0.917] | 0.956 |
| 4 | in-domain GAT · union of cues (reference) | 0.940 | 0.852 | 0.893 ± 0.002 | [0.869, 0.916] | 0.954 |
| 5 | in-domain plain · no consolidation: one random annotator | 0.959 | 0.828 | 0.888 ± 0.006 | [0.868, 0.908] | 0.954 |
| 6 | in-domain plain · agreed items only | 0.966 | 0.812 | 0.882 ± 0.009 | [0.862, 0.902] | 0.951 |
| 7 | in-domain GAT · no consolidation: one random annotator | 0.946 | 0.826 | 0.882 ± 0.007 | [0.861, 0.902] | 0.950 |
| 8 | in-domain GAT · agreed items only | 0.953 | 0.821 | 0.882 ± 0.011 | [0.862, 0.902] | 0.949 |
| 9 | in-domain plain · unanimous cues | 0.981 | 0.771 | 0.863 ± 0.005 | [0.840, 0.886] | 0.946 |
| 10 | in-domain GAT · unanimous cues | 0.976 | 0.770 | 0.861 ± 0.007 | [0.836, 0.885] | 0.945 |
| 11 | D-NEG plain · socc | 0.985 | 0.716 | 0.829 | [0.800, 0.855] | 0.935 |
| 12 | D-NEG GAT · conan | 0.965 | 0.705 | 0.815 | [0.780, 0.847] | 0.930 |
| 13 | D-NEG GAT · sfu | 0.976 | 0.683 | 0.803 | [0.772, 0.834] | 0.927 |
| 14 | D-NEG plain · sfu | 0.970 | 0.646 | 0.776 | [0.743, 0.807] | 0.918 |
| 15 | D-NEG GAT · socc | 0.826 | 0.719 | 0.769 | [0.739, 0.797] | 0.906 |
| 16 | D-NEG plain · conan | 0.752 | 0.683 | 0.716 | [0.667, 0.759] | 0.885 |
| 17 | D-NEG plain · bioscope_abstracts | 0.961 | 0.548 | 0.698 | [0.649, 0.742] | 0.905 |
| 18 | D-NEG plain · dt_neg | 0.765 | 0.576 | 0.657 | [0.611, 0.700] | 0.880 |
| 19 | D-NEG GAT · bioscope_abstracts | 0.952 | 0.393 | 0.557 | [0.486, 0.620] | 0.873 |
| 20 | D-NEG plain · bioscope_full | 0.965 | 0.306 | 0.465 | [0.401, 0.527] | 0.863 |
| 21 | D-NEG GAT · bioscope_full | 0.955 | 0.236 | 0.378 | [0.310, 0.447] | 0.850 |
| 22 | D-NEG GAT · dt_neg ⚠ | 0.070 | 0.688 | 0.127 | [0.107, 0.148] | 0.368 |

### Scope

| # | system | P | R | F1 | 95% CI | exact |
|---|---|---|---|---|---|---|
| 1 | in-domain GAT · no consolidation: all annotations | 0.795 | 0.785 | **0.790 ± 0.004** | [0.755, 0.821] | 0.495 |
| 2 | in-domain plain · no consolidation: all annotations | 0.768 | 0.784 | 0.776 ± 0.006 | [0.741, 0.808] | 0.460 |
| 3 | in-domain plain · Dawid–Skene (reference) | 0.774 | 0.763 | 0.768 ± 0.003 | [0.726, 0.807] | 0.451 |
| 4 | in-domain plain · intersection of scopes | 0.793 | 0.732 | 0.761 ± 0.004 | [0.726, 0.796] | 0.454 |
| 5 | in-domain GAT · no consolidation: one random annotator | 0.778 | 0.744 | 0.760 ± 0.014 | [0.725, 0.792] | 0.435 |
| 6 | in-domain plain · union of scopes | 0.717 | 0.809 | 0.760 ± 0.022 | [0.728, 0.791] | 0.421 |
| 7 | in-domain GAT · union of scopes | 0.724 | 0.798 | 0.759 ± 0.002 | [0.731, 0.787] | 0.424 |
| 8 | in-domain GAT · Dawid–Skene (reference) | 0.776 | 0.732 | 0.753 ± 0.009 | [0.712, 0.789] | 0.419 |
| 9 | in-domain GAT · intersection of scopes | 0.779 | 0.714 | 0.745 ± 0.016 | [0.706, 0.780] | 0.423 |
| 10 | in-domain plain · no consolidation: one random annotator ⚠ | 0.703 | 0.724 | 0.712 ± 0.059 | [0.666, 0.754] | 0.378 |
| 11 | in-domain plain · agreed items only | 0.749 | 0.644 | 0.691 ± 0.009 | [0.651, 0.728] | 0.385 |
| 12 | D-NEG GAT · dt_neg | 0.673 | 0.687 | 0.680 | [0.647, 0.709] | 0.284 |
| 13 | in-domain GAT · agreed items only | 0.721 | 0.616 | 0.663 ± 0.017 | [0.621, 0.702] | 0.334 |
| 14 | D-NEG plain · conan | 0.542 | 0.800 | 0.646 | [0.606, 0.680] | 0.234 |
| 15 | D-NEG plain · dt_neg | 0.693 | 0.598 | 0.642 | [0.604, 0.678] | 0.213 |
| 16 | D-NEG GAT · conan | 0.536 | 0.755 | 0.627 | [0.592, 0.657] | 0.251 |
| 17 | D-NEG GAT · bioscope_abstracts | 0.611 | 0.599 | 0.605 | [0.572, 0.634] | 0.208 |
| 18 | D-NEG plain · sfu | 0.678 | 0.535 | 0.598 | [0.558, 0.635] | 0.249 |
| 19 | D-NEG plain · bioscope_abstracts | 0.585 | 0.523 | 0.553 | [0.512, 0.589] | 0.251 |
| 20 | D-NEG GAT · socc | 0.539 | 0.456 | 0.494 | [0.455, 0.531] | 0.178 |
| 21 | D-NEG GAT · bioscope_full | 0.618 | 0.397 | 0.484 | [0.446, 0.518] | 0.146 |
| 22 | D-NEG GAT · sfu | 0.620 | 0.373 | 0.466 | [0.425, 0.502] | 0.184 |
| 23 | D-NEG plain · bioscope_full | 0.618 | 0.369 | 0.462 | [0.416, 0.501] | 0.175 |
| 24 | D-NEG plain · socc | 0.615 | 0.349 | 0.445 | [0.406, 0.479] | 0.170 |

## Caveats

- **⚠ D-NEG GAT · dt_neg (cue) is broken as published.** It marks every word as a cue in 428
  of the 1422 sentences, almost only short ones (2 words: 100 of 166 sentences; ≥ 12 words: 7
  of 346). Rerun locally with identical predictions; the conan GAT cue model loads through the
  same code with identical config and tokenizer files and never does this. Exclude it from the
  cue comparison or report it with a footnote. The plain dt_neg cue model and the dt_neg scope
  models behave normally.
- **⚠ Scope · plain · one random annotator: one failed run.** Seed 43, fold 3 collapsed
  (P 0.28, F1 0.36; the other 14 runs of this system: F1 0.58–0.84). Per-seed pooled F1: 0.729 /
  0.658 / 0.772. This is training instability, not a pipeline error, but it inflates the std and
  the Δ of that row; seeds 42 and 44 alone average 0.750, still about 0.02 below the reference.
- Scope human agreement covers only the 508/602 groups with an identical cue from both
  annotators, while the models are scored on all groups with the gold cue given; the two are
  close but not computed on exactly the same units.
- Every sentence has only 2 of the 3 annotators, so "individual annotators" means the two
  annotations each sentence actually has.
- p values are from 5000 interview-bootstrap replicates (resolution ≈ 0.0002); "p < 0.001" means
  no replicate crossed zero.

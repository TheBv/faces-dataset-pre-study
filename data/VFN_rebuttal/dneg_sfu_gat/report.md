# D-NEG SFU (GAT) on interviews 36, 14, 2, 15

Cue model `D-NEG/cue-gat-de-sfu`, scope model `D-NEG/scope-gat-de-sfu`. 210 sentences, 48 consolidated negation groups. Word-level micro P/R/F1; 95% CI from 5000 bootstrap replicates over sentences. Scope is predicted with the gold cue given. 0 inputs were truncated.

## cue

| gold | P | R | F1 | 95% CI | exact | units |
|---|---|---|---|---|---|---|
| individual annotators (pooled) | 0.903 | 0.730 | 0.807 | [0.711, 0.887] | 0.931 | 420 |
| annotator Andy | 0.893 | 0.781 | 0.833 | [0.706, 0.929] | 0.930 | 129 |
| annotator Leon | 1.000 | 0.724 | 0.840 | [0.718, 0.933] | 0.946 | 149 |
| annotator Patrick | 0.826 | 0.679 | 0.745 | [0.564, 0.873] | 0.915 | 142 |
| consolidated reference | 1.000 | 0.720 | 0.837 | [0.750, 0.907] | 0.933 | 210 |
| *human: annotator vs. annotator* | 0.876 | 0.876 | 0.876 | [0.806, 0.938] | 0.948 | 420 |

## scope

| gold | P | R | F1 | 95% CI | exact | units |
|---|---|---|---|---|---|---|
| individual annotators (pooled) | 0.608 | 0.373 | 0.463 | [0.332, 0.588] | 0.161 | 87 |
| annotator Andy | 0.564 | 0.370 | 0.447 | [0.292, 0.592] | 0.125 | 32 |
| annotator Leon | 0.840 | 0.404 | 0.545 | [0.365, 0.700] | 0.222 | 27 |
| annotator Patrick | 0.493 | 0.347 | 0.407 | [0.250, 0.578] | 0.143 | 28 |
| consolidated reference | 0.583 | 0.362 | 0.447 | [0.325, 0.568] | 0.167 | 48 |
| *human: annotator vs. annotator* | 0.897 | 0.897 | 0.897 | [0.804, 0.981] | 0.784 | 74 |

Units: sentences per annotation (cue) or negation groups per annotation (scope). Human scope agreement only covers groups where both annotators marked the identical cue.

# Negation CV report

1422 test sentences from 27 interviews, 5 folds, 342 consolidated scope groups. F1 is pooled over all folds (micro, word level); ± is std over seeds; [CI] is a 95% interview-level bootstrap interval (5000 replicates).


## CUE

Human agreement, annotator vs annotator: F1 0.871 [0.847, 0.895], exact 0.949


### gold: reference

| system | training data | P | R | F1 | 95% CI | exact |
|---|---|---|---|---|---|---|
| cue_plain_reference_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.937 ± 0.006 | 0.870 ± 0.004 | 0.902 ± 0.002 | [0.880, 0.925] | 0.957 ± 0.002 |
| cue_gat_annotators_all_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.957 ± 0.004 | 0.850 ± 0.015 | 0.900 ± 0.009 | [0.880, 0.921] | 0.958 ± 0.005 |
| cue_plain_annotators_all_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.953 ± 0.008 | 0.847 ± 0.007 | 0.897 ± 0.005 | [0.876, 0.917] | 0.956 ± 0.002 |
| cue_gat_reference_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.940 ± 0.017 | 0.852 ± 0.016 | 0.893 ± 0.002 | [0.869, 0.916] | 0.954 ± 0.001 |
| cue_plain_annotator_single_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.959 ± 0.011 | 0.828 ± 0.018 | 0.888 ± 0.006 | [0.868, 0.908] | 0.954 ± 0.002 |
| cue_plain_agreed_only_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.966 ± 0.010 | 0.812 ± 0.010 | 0.882 ± 0.009 | [0.862, 0.902] | 0.951 ± 0.004 |
| cue_gat_annotator_single_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.946 ± 0.010 | 0.826 ± 0.012 | 0.882 ± 0.007 | [0.861, 0.902] | 0.950 ± 0.003 |
| cue_gat_agreed_only_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.953 ± 0.026 | 0.821 ± 0.004 | 0.882 ± 0.011 | [0.862, 0.902] | 0.949 ± 0.006 |
| cue_plain_baseline_cue_unanimous_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.981 ± 0.005 | 0.771 ± 0.009 | 0.863 ± 0.005 | [0.840, 0.886] | 0.946 ± 0.002 |
| cue_gat_baseline_cue_unanimous_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.976 ± 0.005 | 0.770 ± 0.013 | 0.861 ± 0.007 | [0.836, 0.885] | 0.945 ± 0.004 |
| D-NEG/cue-de-socc | D-NEG: socc | 0.985 | 0.716 | 0.829 | [0.800, 0.855] | 0.935 |
| D-NEG/cue-gat-de-conan | D-NEG: conan | 0.965 | 0.705 | 0.815 | [0.780, 0.847] | 0.930 |
| D-NEG/cue-gat-de-sfu | D-NEG: sfu | 0.976 | 0.683 | 0.803 | [0.772, 0.834] | 0.927 |
| D-NEG/cue-de-sfu | D-NEG: sfu | 0.970 | 0.646 | 0.776 | [0.743, 0.807] | 0.918 |
| D-NEG/cue-gat-de-socc | D-NEG: socc | 0.826 | 0.719 | 0.769 | [0.739, 0.797] | 0.906 |
| D-NEG/cue-de-conan | D-NEG: conan | 0.752 | 0.683 | 0.716 | [0.667, 0.759] | 0.885 |
| D-NEG/cue-de-bioscope_abstracts | D-NEG: bioscope_abstracts | 0.961 | 0.548 | 0.698 | [0.649, 0.742] | 0.905 |
| D-NEG/cue-de-dt_neg | D-NEG: dt_neg | 0.765 | 0.576 | 0.657 | [0.611, 0.700] | 0.880 |
| D-NEG/cue-gat-de-bioscope_abstracts | D-NEG: bioscope_abstracts | 0.952 | 0.393 | 0.557 | [0.486, 0.620] | 0.873 |
| D-NEG/cue-de-bioscope_full | D-NEG: bioscope_full | 0.965 | 0.306 | 0.465 | [0.401, 0.527] | 0.863 |
| D-NEG/cue-gat-de-bioscope_full | D-NEG: bioscope_full | 0.955 | 0.236 | 0.378 | [0.310, 0.447] | 0.850 |
| D-NEG/cue-gat-de-dt_neg | D-NEG: dt_neg | 0.070 | 0.688 | 0.127 | [0.107, 0.148] | 0.368 |

### gold: individual annotators (consolidation-free)

| system | training data | P | R | F1 | 95% CI | exact |
|---|---|---|---|---|---|---|
| cue_gat_annotators_all_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.878 ± 0.005 | 0.882 ± 0.013 | 0.880 ± 0.004 | [0.863, 0.898] | 0.952 ± 0.003 |
| cue_plain_annotators_all_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.876 ± 0.007 | 0.881 ± 0.006 | 0.878 ± 0.004 | [0.860, 0.896] | 0.952 ± 0.001 |
| cue_plain_reference_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.854 ± 0.006 | 0.897 ± 0.004 | 0.875 ± 0.002 | [0.856, 0.895] | 0.949 ± 0.002 |
| cue_gat_reference_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.864 ± 0.019 | 0.886 ± 0.013 | 0.874 ± 0.004 | [0.855, 0.893] | 0.949 ± 0.002 |
| cue_plain_annotator_single_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.884 ± 0.015 | 0.863 ± 0.015 | 0.873 ± 0.003 | [0.855, 0.892] | 0.951 ± 0.001 |
| cue_plain_agreed_only_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.894 ± 0.005 | 0.850 ± 0.011 | 0.871 ± 0.008 | [0.853, 0.890] | 0.949 ± 0.003 |
| cue_gat_agreed_only_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.881 ± 0.023 | 0.859 ± 0.002 | 0.870 ± 0.011 | [0.852, 0.888] | 0.948 ± 0.006 |
| cue_gat_annotator_single_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.873 ± 0.009 | 0.862 ± 0.008 | 0.868 ± 0.002 | [0.849, 0.887] | 0.947 ± 0.001 |
| cue_plain_baseline_cue_unanimous_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.909 ± 0.007 | 0.807 ± 0.008 | 0.855 ± 0.005 | [0.835, 0.875] | 0.946 ± 0.002 |
| cue_gat_baseline_cue_unanimous_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.907 ± 0.006 | 0.809 ± 0.011 | 0.855 ± 0.004 | [0.834, 0.877] | 0.945 ± 0.002 |
| D-NEG/cue-de-socc | D-NEG: socc | 0.934 | 0.766 | 0.842 | [0.815, 0.867] | 0.943 |
| D-NEG/cue-gat-de-conan | D-NEG: conan | 0.911 | 0.750 | 0.823 | [0.788, 0.853] | 0.938 |
| D-NEG/cue-gat-de-sfu | D-NEG: sfu | 0.921 | 0.728 | 0.813 | [0.784, 0.842] | 0.935 |
| D-NEG/cue-de-sfu | D-NEG: sfu | 0.919 | 0.691 | 0.789 | [0.755, 0.822] | 0.928 |
| D-NEG/cue-gat-de-socc | D-NEG: socc | 0.776 | 0.763 | 0.769 | [0.741, 0.796] | 0.912 |
| D-NEG/cue-de-bioscope_abstracts | D-NEG: bioscope_abstracts | 0.908 | 0.584 | 0.711 | [0.661, 0.756] | 0.914 |
| D-NEG/cue-de-conan | D-NEG: conan | 0.700 | 0.718 | 0.709 | [0.664, 0.749] | 0.890 |
| D-NEG/cue-de-dt_neg | D-NEG: dt_neg | 0.720 | 0.613 | 0.662 | [0.617, 0.705] | 0.887 |
| D-NEG/cue-gat-de-bioscope_abstracts | D-NEG: bioscope_abstracts | 0.908 | 0.424 | 0.578 | [0.507, 0.641] | 0.885 |
| D-NEG/cue-de-bioscope_full | D-NEG: bioscope_full | 0.888 | 0.318 | 0.469 | [0.403, 0.533] | 0.872 |
| D-NEG/cue-gat-de-bioscope_full | D-NEG: bioscope_full | 0.886 | 0.248 | 0.388 | [0.314, 0.460] | 0.861 |
| D-NEG/cue-gat-de-dt_neg | D-NEG: dt_neg | 0.064 | 0.707 | 0.117 | [0.098, 0.136] | 0.367 |

### gold: baseline_cue_unanimous

| system | training data | P | R | F1 | 95% CI | exact |
|---|---|---|---|---|---|---|
| cue_plain_agreed_only_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.822 ± 0.004 | 0.891 ± 0.014 | 0.855 ± 0.009 | [0.831, 0.878] | 0.946 ± 0.002 |
| cue_plain_annotators_all_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.799 ± 0.007 | 0.917 ± 0.004 | 0.854 ± 0.003 | [0.832, 0.876] | 0.945 ± 0.001 |
| cue_plain_annotator_single_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.811 ± 0.018 | 0.902 ± 0.011 | 0.854 ± 0.007 | [0.831, 0.878] | 0.946 ± 0.003 |
| cue_gat_agreed_only_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.810 ± 0.022 | 0.901 ± 0.002 | 0.853 ± 0.012 | [0.830, 0.877] | 0.945 ± 0.006 |
| cue_gat_annotators_all_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.799 ± 0.007 | 0.915 ± 0.009 | 0.853 ± 0.001 | [0.832, 0.876] | 0.944 ± 0.001 |
| D-NEG/cue-de-socc | D-NEG: socc | 0.880 | 0.826 | 0.852 | [0.821, 0.882] | 0.949 |
| cue_gat_reference_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.788 ± 0.022 | 0.921 ± 0.009 | 0.849 ± 0.010 | [0.828, 0.872] | 0.942 ± 0.003 |
| cue_gat_annotator_single_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.802 ± 0.011 | 0.902 ± 0.006 | 0.849 ± 0.005 | [0.825, 0.874] | 0.944 ± 0.001 |
| cue_gat_baseline_cue_unanimous_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.840 ± 0.008 | 0.854 ± 0.009 | 0.847 ± 0.001 | [0.823, 0.872] | 0.944 ± 0.001 |
| cue_plain_baseline_cue_unanimous_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.838 ± 0.009 | 0.849 ± 0.008 | 0.843 ± 0.006 | [0.819, 0.868] | 0.945 ± 0.002 |
| cue_plain_reference_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.772 ± 0.005 | 0.924 ± 0.004 | 0.841 ± 0.002 | [0.818, 0.866] | 0.940 ± 0.002 |
| D-NEG/cue-gat-de-conan | D-NEG: conan | 0.854 | 0.804 | 0.828 | [0.789, 0.862] | 0.943 |
| D-NEG/cue-gat-de-sfu | D-NEG: sfu | 0.863 | 0.779 | 0.819 | [0.788, 0.849] | 0.940 |
| D-NEG/cue-de-sfu | D-NEG: sfu | 0.865 | 0.743 | 0.799 | [0.761, 0.838] | 0.935 |
| D-NEG/cue-gat-de-socc | D-NEG: socc | 0.726 | 0.815 | 0.768 | [0.735, 0.798] | 0.917 |
| D-NEG/cue-de-bioscope_abstracts | D-NEG: bioscope_abstracts | 0.852 | 0.627 | 0.722 | [0.671, 0.772] | 0.922 |
| D-NEG/cue-de-conan | D-NEG: conan | 0.647 | 0.757 | 0.698 | [0.654, 0.738] | 0.893 |
| D-NEG/cue-de-dt_neg | D-NEG: dt_neg | 0.675 | 0.656 | 0.665 | [0.619, 0.711] | 0.894 |
| D-NEG/cue-gat-de-bioscope_abstracts | D-NEG: bioscope_abstracts | 0.857 | 0.457 | 0.596 | [0.523, 0.661] | 0.896 |
| D-NEG/cue-de-bioscope_full | D-NEG: bioscope_full | 0.805 | 0.330 | 0.468 | [0.395, 0.536] | 0.878 |
| D-NEG/cue-gat-de-bioscope_full | D-NEG: bioscope_full | 0.807 | 0.257 | 0.390 | [0.308, 0.472] | 0.871 |
| D-NEG/cue-gat-de-dt_neg | D-NEG: dt_neg | 0.058 | 0.732 | 0.107 | [0.089, 0.125] | 0.364 |

### consolidation strategies

Rows: how the training labels were built. Columns: gold used for scoring (F1, pooled CV). Scoring against a consolidated gold favours training on the same consolidation, so the consolidation-free column (individual annotators) is the main criterion. Δ: F1 difference against the reference strategy on that column, with 95% interview-bootstrap CI and Holm-adjusted p (per architecture and gold).


**gat**

| training labels | individual annotators | reference gold | unanimous gold |
|---|---|---|---|
| union of cues (reference) | 0.874 ± 0.004 | 0.893 ± 0.002 | 0.849 ± 0.010 |
| unanimous cues | 0.855 ± 0.004<br>Δ -0.019 [-0.036, -0.003], p=0.083 | 0.861 ± 0.007<br>Δ -0.033 [-0.054, -0.012], p=0.011 | 0.847 ± 0.001<br>Δ -0.003 [-0.019, +0.014], p=1.000 |
| no consolidation: all annotations | 0.880 ± 0.004<br>Δ +0.006 [-0.004, +0.017], p=0.701 | 0.900 ± 0.009<br>Δ +0.007 [-0.006, +0.020], p=0.298 | 0.853 ± 0.001<br>Δ +0.004 [-0.005, +0.014], p=1.000 |
| no consolidation: one random annotator | 0.868 ± 0.002<br>Δ -0.007 [-0.017, +0.005], p=0.701 | 0.882 ± 0.007<br>Δ -0.011 [-0.025, +0.002], p=0.244 | 0.849 ± 0.005<br>Δ -0.000 [-0.014, +0.015], p=1.000 |
| agreed items only | 0.870 ± 0.011<br>Δ -0.005 [-0.013, +0.005], p=0.701 | 0.882 ± 0.011<br>Δ -0.012 [-0.024, +0.001], p=0.244 | 0.853 ± 0.012<br>Δ +0.004 [-0.007, +0.015], p=1.000 |

**plain**

| training labels | individual annotators | reference gold | unanimous gold |
|---|---|---|---|
| union of cues (reference) | 0.875 ± 0.002 | 0.902 ± 0.002 | 0.841 ± 0.002 |
| unanimous cues | 0.855 ± 0.005<br>Δ -0.020 [-0.038, -0.003], p=0.070 | 0.863 ± 0.005<br>Δ -0.039 [-0.062, -0.020], p=0.000 | 0.843 ± 0.006<br>Δ +0.002 [-0.017, +0.020], p=0.833 |
| no consolidation: all annotations | 0.878 ± 0.004<br>Δ +0.003 [-0.006, +0.014], p=1.000 | 0.897 ± 0.005<br>Δ -0.005 [-0.016, +0.005], p=0.283 | 0.854 ± 0.003<br>Δ +0.013 [+0.001, +0.025], p=0.117 |
| no consolidation: one random annotator | 0.873 ± 0.003<br>Δ -0.002 [-0.016, +0.012], p=1.000 | 0.888 ± 0.006<br>Δ -0.014 [-0.031, +0.002], p=0.167 | 0.854 ± 0.007<br>Δ +0.013 [-0.005, +0.029], p=0.412 |
| agreed items only | 0.871 ± 0.008<br>Δ -0.004 [-0.020, +0.009], p=1.000 | 0.882 ± 0.009<br>Δ -0.020 [-0.038, -0.005], p=0.016 | 0.855 ± 0.009<br>Δ +0.014 [-0.005, +0.030], p=0.412 |

## SCOPE

Human agreement, annotator vs annotator: F1 0.863 [0.823, 0.900], exact 0.693 (on 508/602 annotator groups whose cue the other annotator marked identically)


### gold: reference

| system | training data | P | R | F1 | 95% CI | exact |
|---|---|---|---|---|---|---|
| scope_gat_annotators_all_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.795 ± 0.004 | 0.785 ± 0.011 | 0.790 ± 0.004 | [0.755, 0.821] | 0.495 ± 0.016 |
| scope_plain_annotators_all_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.768 ± 0.019 | 0.784 ± 0.019 | 0.776 ± 0.006 | [0.741, 0.808] | 0.460 ± 0.009 |
| scope_plain_reference_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.774 ± 0.010 | 0.763 ± 0.016 | 0.768 ± 0.003 | [0.726, 0.807] | 0.451 ± 0.039 |
| scope_plain_baseline_scope_intersection_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.793 ± 0.008 | 0.732 ± 0.013 | 0.761 ± 0.004 | [0.726, 0.796] | 0.454 ± 0.008 |
| scope_gat_annotator_single_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.778 ± 0.020 | 0.744 ± 0.028 | 0.760 ± 0.014 | [0.725, 0.792] | 0.435 ± 0.035 |
| scope_plain_baseline_scope_union_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.717 ± 0.016 | 0.809 ± 0.030 | 0.760 ± 0.022 | [0.728, 0.791] | 0.421 ± 0.034 |
| scope_gat_baseline_scope_union_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.724 ± 0.022 | 0.798 ± 0.024 | 0.759 ± 0.002 | [0.731, 0.787] | 0.424 ± 0.006 |
| scope_gat_reference_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.776 ± 0.018 | 0.732 ± 0.033 | 0.753 ± 0.009 | [0.712, 0.789] | 0.419 ± 0.038 |
| scope_gat_baseline_scope_intersection_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.779 ± 0.007 | 0.714 ± 0.035 | 0.745 ± 0.016 | [0.706, 0.780] | 0.423 ± 0.019 |
| scope_plain_annotator_single_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.703 ± 0.090 | 0.724 ± 0.034 | 0.712 ± 0.059 | [0.666, 0.754] | 0.378 ± 0.069 |
| scope_plain_agreed_only_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.749 ± 0.045 | 0.644 ± 0.030 | 0.691 ± 0.009 | [0.651, 0.728] | 0.385 ± 0.025 |
| D-NEG/scope-gat-de-dt_neg | D-NEG: dt_neg | 0.673 | 0.687 | 0.680 | [0.647, 0.709] | 0.284 |
| scope_gat_agreed_only_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.721 ± 0.030 | 0.616 ± 0.044 | 0.663 ± 0.017 | [0.621, 0.702] | 0.334 ± 0.019 |
| D-NEG/scope-de-conan | D-NEG: conan | 0.542 | 0.800 | 0.646 | [0.606, 0.680] | 0.234 |
| D-NEG/scope-de-dt_neg | D-NEG: dt_neg | 0.693 | 0.598 | 0.642 | [0.604, 0.678] | 0.213 |
| D-NEG/scope-gat-de-conan | D-NEG: conan | 0.536 | 0.755 | 0.627 | [0.592, 0.657] | 0.251 |
| D-NEG/scope-gat-de-bioscope_abstracts | D-NEG: bioscope_abstracts | 0.611 | 0.599 | 0.605 | [0.572, 0.634] | 0.208 |
| D-NEG/scope-de-sfu | D-NEG: sfu | 0.678 | 0.535 | 0.598 | [0.558, 0.635] | 0.249 |
| D-NEG/scope-de-bioscope_abstracts | D-NEG: bioscope_abstracts | 0.585 | 0.523 | 0.553 | [0.512, 0.589] | 0.251 |
| D-NEG/scope-gat-de-socc | D-NEG: socc | 0.539 | 0.456 | 0.494 | [0.455, 0.531] | 0.178 |
| D-NEG/scope-gat-de-bioscope_full | D-NEG: bioscope_full | 0.618 | 0.397 | 0.484 | [0.446, 0.518] | 0.146 |
| D-NEG/scope-gat-de-sfu | D-NEG: sfu | 0.620 | 0.373 | 0.466 | [0.425, 0.502] | 0.184 |
| D-NEG/scope-de-bioscope_full | D-NEG: bioscope_full | 0.618 | 0.369 | 0.462 | [0.416, 0.501] | 0.175 |
| D-NEG/scope-de-socc | D-NEG: socc | 0.615 | 0.349 | 0.445 | [0.406, 0.479] | 0.170 |

### gold: individual annotators (consolidation-free)

| system | training data | P | R | F1 | 95% CI | exact |
|---|---|---|---|---|---|---|
| scope_gat_annotators_all_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.813 ± 0.002 | 0.759 ± 0.015 | 0.785 ± 0.007 | [0.751, 0.816] | 0.498 ± 0.025 |
| scope_plain_annotators_all_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.791 ± 0.015 | 0.765 ± 0.022 | 0.777 ± 0.009 | [0.744, 0.809] | 0.478 ± 0.012 |
| scope_plain_reference_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.800 ± 0.007 | 0.748 ± 0.020 | 0.773 ± 0.008 | [0.733, 0.810] | 0.456 ± 0.038 |
| scope_plain_baseline_scope_intersection_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.820 ± 0.008 | 0.716 ± 0.011 | 0.764 ± 0.005 | [0.731, 0.797] | 0.464 ± 0.013 |
| scope_gat_annotator_single_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.804 ± 0.028 | 0.726 ± 0.026 | 0.762 ± 0.016 | [0.728, 0.794] | 0.436 ± 0.040 |
| scope_plain_baseline_scope_union_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.736 ± 0.019 | 0.788 ± 0.032 | 0.761 ± 0.025 | [0.728, 0.793] | 0.425 ± 0.039 |
| scope_gat_baseline_scope_union_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.741 ± 0.024 | 0.776 ± 0.023 | 0.757 ± 0.005 | [0.727, 0.787] | 0.427 ± 0.011 |
| scope_gat_reference_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.799 ± 0.018 | 0.712 ± 0.033 | 0.753 ± 0.011 | [0.715, 0.786] | 0.414 ± 0.044 |
| scope_gat_baseline_scope_intersection_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.809 ± 0.008 | 0.697 ± 0.030 | 0.749 ± 0.014 | [0.713, 0.782] | 0.430 ± 0.027 |
| scope_plain_annotator_single_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.730 ± 0.090 | 0.712 ± 0.035 | 0.720 ± 0.057 | [0.674, 0.763] | 0.385 ± 0.069 |
| scope_plain_agreed_only_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.775 ± 0.043 | 0.630 ± 0.031 | 0.694 ± 0.006 | [0.655, 0.728] | 0.391 ± 0.019 |
| D-NEG/scope-gat-de-dt_neg | D-NEG: dt_neg | 0.707 | 0.678 | 0.692 | [0.660, 0.721] | 0.304 |
| scope_gat_agreed_only_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.748 ± 0.034 | 0.603 ± 0.043 | 0.667 ± 0.020 | [0.627, 0.703] | 0.346 ± 0.028 |
| D-NEG/scope-de-conan | D-NEG: conan | 0.577 | 0.787 | 0.666 | [0.630, 0.696] | 0.253 |
| D-NEG/scope-de-dt_neg | D-NEG: dt_neg | 0.732 | 0.586 | 0.651 | [0.614, 0.686] | 0.220 |
| D-NEG/scope-gat-de-conan | D-NEG: conan | 0.569 | 0.745 | 0.645 | [0.610, 0.678] | 0.271 |
| D-NEG/scope-de-sfu | D-NEG: sfu | 0.719 | 0.534 | 0.613 | [0.570, 0.651] | 0.240 |
| D-NEG/scope-gat-de-bioscope_abstracts | D-NEG: bioscope_abstracts | 0.640 | 0.583 | 0.610 | [0.574, 0.641] | 0.209 |
| D-NEG/scope-de-bioscope_abstracts | D-NEG: bioscope_abstracts | 0.624 | 0.517 | 0.565 | [0.524, 0.604] | 0.243 |
| D-NEG/scope-gat-de-socc | D-NEG: socc | 0.570 | 0.450 | 0.503 | [0.466, 0.539] | 0.161 |
| D-NEG/scope-gat-de-bioscope_full | D-NEG: bioscope_full | 0.653 | 0.389 | 0.488 | [0.451, 0.522] | 0.130 |
| D-NEG/scope-gat-de-sfu | D-NEG: sfu | 0.651 | 0.367 | 0.469 | [0.431, 0.504] | 0.164 |
| D-NEG/scope-de-bioscope_full | D-NEG: bioscope_full | 0.654 | 0.361 | 0.465 | [0.424, 0.503] | 0.156 |
| D-NEG/scope-de-socc | D-NEG: socc | 0.655 | 0.344 | 0.452 | [0.415, 0.485] | 0.150 |

### gold: baseline_scope_intersection

| system | training data | P | R | F1 | 95% CI | exact |
|---|---|---|---|---|---|---|
| scope_gat_annotators_all_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.766 ± 0.002 | 0.815 ± 0.014 | 0.790 ± 0.006 | [0.754, 0.822] | 0.490 ± 0.016 |
| scope_plain_annotators_all_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.739 ± 0.018 | 0.814 ± 0.027 | 0.774 ± 0.014 | [0.739, 0.807] | 0.465 ± 0.005 |
| scope_plain_baseline_scope_intersection_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.773 ± 0.010 | 0.768 ± 0.013 | 0.771 ± 0.005 | [0.733, 0.808] | 0.466 ± 0.019 |
| scope_plain_reference_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.746 ± 0.012 | 0.793 ± 0.015 | 0.769 ± 0.001 | [0.725, 0.809] | 0.448 ± 0.037 |
| scope_gat_annotator_single_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.756 ± 0.026 | 0.778 ± 0.027 | 0.767 ± 0.017 | [0.732, 0.799] | 0.437 ± 0.035 |
| scope_gat_baseline_scope_intersection_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.764 ± 0.011 | 0.754 ± 0.032 | 0.758 ± 0.011 | [0.718, 0.794] | 0.436 ± 0.016 |
| scope_gat_reference_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.747 ± 0.021 | 0.759 ± 0.030 | 0.753 ± 0.005 | [0.713, 0.788] | 0.410 ± 0.039 |
| scope_plain_baseline_scope_union_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.682 ± 0.018 | 0.829 ± 0.032 | 0.748 ± 0.023 | [0.710, 0.784] | 0.413 ± 0.029 |
| scope_gat_baseline_scope_union_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.685 ± 0.020 | 0.814 ± 0.025 | 0.744 ± 0.002 | [0.708, 0.777] | 0.413 ± 0.009 |
| scope_plain_annotator_single_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.685 ± 0.089 | 0.759 ± 0.038 | 0.719 ± 0.062 | [0.673, 0.761] | 0.378 ± 0.069 |
| scope_plain_agreed_only_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.730 ± 0.048 | 0.676 ± 0.028 | 0.701 ± 0.012 | [0.657, 0.739] | 0.388 ± 0.025 |
| D-NEG/scope-gat-de-dt_neg | D-NEG: dt_neg | 0.660 | 0.726 | 0.692 | [0.656, 0.725] | 0.289 |
| scope_gat_agreed_only_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.701 ± 0.034 | 0.645 ± 0.045 | 0.670 ± 0.018 | [0.626, 0.711] | 0.338 ± 0.024 |
| D-NEG/scope-de-dt_neg | D-NEG: dt_neg | 0.682 | 0.634 | 0.657 | [0.616, 0.696] | 0.228 |
| D-NEG/scope-de-conan | D-NEG: conan | 0.527 | 0.837 | 0.647 | [0.609, 0.680] | 0.234 |
| D-NEG/scope-gat-de-conan | D-NEG: conan | 0.521 | 0.791 | 0.629 | [0.593, 0.661] | 0.246 |
| D-NEG/scope-de-sfu | D-NEG: sfu | 0.672 | 0.571 | 0.618 | [0.578, 0.656] | 0.257 |
| D-NEG/scope-gat-de-bioscope_abstracts | D-NEG: bioscope_abstracts | 0.600 | 0.634 | 0.616 | [0.585, 0.645] | 0.216 |
| D-NEG/scope-de-bioscope_abstracts | D-NEG: bioscope_abstracts | 0.574 | 0.553 | 0.563 | [0.518, 0.604] | 0.263 |
| D-NEG/scope-gat-de-socc | D-NEG: socc | 0.528 | 0.481 | 0.503 | [0.464, 0.542] | 0.181 |
| D-NEG/scope-gat-de-bioscope_full | D-NEG: bioscope_full | 0.607 | 0.420 | 0.496 | [0.456, 0.534] | 0.161 |
| D-NEG/scope-gat-de-sfu | D-NEG: sfu | 0.607 | 0.393 | 0.477 | [0.433, 0.519] | 0.196 |
| D-NEG/scope-de-bioscope_full | D-NEG: bioscope_full | 0.600 | 0.387 | 0.470 | [0.428, 0.511] | 0.187 |
| D-NEG/scope-de-socc | D-NEG: socc | 0.608 | 0.371 | 0.461 | [0.420, 0.498] | 0.181 |

### gold: baseline_scope_union

| system | training data | P | R | F1 | 95% CI | exact |
|---|---|---|---|---|---|---|
| scope_gat_annotators_all_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.841 ± 0.002 | 0.712 ± 0.015 | 0.771 ± 0.009 | [0.733, 0.805] | 0.483 ± 0.021 |
| scope_plain_annotators_all_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.820 ± 0.017 | 0.717 ± 0.020 | 0.765 ± 0.007 | [0.726, 0.801] | 0.453 ± 0.012 |
| scope_plain_reference_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.836 ± 0.009 | 0.705 ± 0.019 | 0.765 ± 0.010 | [0.725, 0.803] | 0.451 ± 0.037 |
| scope_plain_baseline_scope_union_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.775 ± 0.020 | 0.749 ± 0.032 | 0.762 ± 0.026 | [0.725, 0.796] | 0.423 ± 0.035 |
| scope_gat_baseline_scope_union_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.780 ± 0.027 | 0.735 ± 0.019 | 0.756 ± 0.005 | [0.726, 0.787] | 0.422 ± 0.009 |
| scope_gat_annotator_single_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.833 ± 0.022 | 0.681 ± 0.024 | 0.749 ± 0.014 | [0.709, 0.786] | 0.429 ± 0.038 |
| scope_gat_reference_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.835 ± 0.013 | 0.674 ± 0.036 | 0.745 ± 0.017 | [0.706, 0.781] | 0.411 ± 0.038 |
| scope_plain_baseline_scope_intersection_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.841 ± 0.007 | 0.665 ± 0.012 | 0.743 ± 0.005 | [0.704, 0.780] | 0.434 ± 0.003 |
| scope_gat_baseline_scope_intersection_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.827 ± 0.007 | 0.648 ± 0.031 | 0.726 ± 0.017 | [0.687, 0.763] | 0.404 ± 0.030 |
| scope_plain_annotator_single_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.757 ± 0.093 | 0.667 ± 0.032 | 0.708 ± 0.053 | [0.659, 0.753] | 0.382 ± 0.069 |
| scope_plain_agreed_only_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.798 ± 0.039 | 0.588 ± 0.035 | 0.676 ± 0.012 | [0.637, 0.713] | 0.384 ± 0.025 |
| D-NEG/scope-gat-de-dt_neg | D-NEG: dt_neg | 0.725 | 0.634 | 0.676 | [0.644, 0.706] | 0.307 |
| D-NEG/scope-de-conan | D-NEG: conan | 0.594 | 0.750 | 0.663 | [0.624, 0.695] | 0.257 |
| scope_gat_agreed_only_EuroBERT_EuroBERT-210m | in-domain (CV) | 0.779 ± 0.034 | 0.569 ± 0.040 | 0.656 ± 0.018 | [0.617, 0.694] | 0.345 ± 0.025 |
| D-NEG/scope-de-dt_neg | D-NEG: dt_neg | 0.760 | 0.562 | 0.646 | [0.608, 0.681] | 0.208 |
| D-NEG/scope-gat-de-conan | D-NEG: conan | 0.586 | 0.707 | 0.641 | [0.606, 0.674] | 0.269 |
| D-NEG/scope-gat-de-bioscope_abstracts | D-NEG: bioscope_abstracts | 0.660 | 0.554 | 0.602 | [0.572, 0.631] | 0.213 |
| D-NEG/scope-de-sfu | D-NEG: sfu | 0.730 | 0.494 | 0.589 | [0.551, 0.625] | 0.231 |
| D-NEG/scope-de-bioscope_abstracts | D-NEG: bioscope_abstracts | 0.637 | 0.487 | 0.552 | [0.517, 0.587] | 0.237 |
| D-NEG/scope-gat-de-socc | D-NEG: socc | 0.586 | 0.424 | 0.492 | [0.455, 0.529] | 0.173 |
| D-NEG/scope-gat-de-bioscope_full | D-NEG: bioscope_full | 0.671 | 0.369 | 0.476 | [0.439, 0.513] | 0.126 |
| D-NEG/scope-gat-de-sfu | D-NEG: sfu | 0.670 | 0.345 | 0.456 | [0.419, 0.489] | 0.161 |
| D-NEG/scope-de-bioscope_full | D-NEG: bioscope_full | 0.668 | 0.342 | 0.452 | [0.408, 0.491] | 0.146 |
| D-NEG/scope-de-socc | D-NEG: socc | 0.671 | 0.326 | 0.438 | [0.405, 0.469] | 0.146 |

### consolidation strategies

Rows: how the training labels were built. Columns: gold used for scoring (F1, pooled CV). Scoring against a consolidated gold favours training on the same consolidation, so the consolidation-free column (individual annotators) is the main criterion. Δ: F1 difference against the reference strategy on that column, with 95% interview-bootstrap CI and Holm-adjusted p (per architecture and gold).


**gat**

| training labels | individual annotators | reference gold | union gold | intersection gold |
|---|---|---|---|---|
| Dawid-Skene (reference) | 0.753 ± 0.011 | 0.753 ± 0.009 | 0.745 ± 0.017 | 0.753 ± 0.005 |
| union of scopes | 0.757 ± 0.005<br>Δ +0.005 [-0.025, +0.033], p=1.000 | 0.759 ± 0.002<br>Δ +0.006 [-0.025, +0.037], p=1.000 | 0.756 ± 0.005<br>Δ +0.011 [-0.018, +0.039], p=0.895 | 0.744 ± 0.002<br>Δ -0.009 [-0.042, +0.023], p=1.000 |
| intersection of scopes | 0.749 ± 0.014<br>Δ -0.004 [-0.020, +0.013], p=1.000 | 0.745 ± 0.016<br>Δ -0.008 [-0.027, +0.015], p=1.000 | 0.726 ± 0.017<br>Δ -0.019 [-0.036, +0.000], p=0.154 | 0.758 ± 0.011<br>Δ +0.006 [-0.014, +0.030], p=1.000 |
| no consolidation: all annotations | 0.785 ± 0.007<br>Δ +0.033 [+0.021, +0.045], p=0.000 | 0.790 ± 0.004<br>Δ +0.037 [+0.020, +0.057], p=0.000 | 0.771 ± 0.009<br>Δ +0.026 [+0.011, +0.041], p=0.000 | 0.790 ± 0.006<br>Δ +0.037 [+0.020, +0.057], p=0.000 |
| no consolidation: one random annotator | 0.762 ± 0.016<br>Δ +0.010 [-0.003, +0.023], p=0.401 | 0.760 ± 0.014<br>Δ +0.008 [-0.011, +0.027], p=1.000 | 0.749 ± 0.014<br>Δ +0.004 [-0.013, +0.020], p=0.895 | 0.767 ± 0.017<br>Δ +0.014 [-0.001, +0.033], p=0.210 |
| agreed items only | 0.667 ± 0.020<br>Δ -0.086 [-0.107, -0.064], p=0.000 | 0.663 ± 0.017<br>Δ -0.090 [-0.113, -0.065], p=0.000 | 0.656 ± 0.018<br>Δ -0.089 [-0.113, -0.066], p=0.000 | 0.670 ± 0.018<br>Δ -0.082 [-0.108, -0.054], p=0.000 |

**plain**

| training labels | individual annotators | reference gold | union gold | intersection gold |
|---|---|---|---|---|
| Dawid-Skene (reference) | 0.773 ± 0.008 | 0.768 ± 0.003 | 0.765 ± 0.010 | 0.769 ± 0.001 |
| union of scopes | 0.761 ± 0.025<br>Δ -0.011 [-0.033, +0.010], p=0.859 | 0.760 ± 0.022<br>Δ -0.008 [-0.029, +0.012], p=1.000 | 0.762 ± 0.026<br>Δ -0.003 [-0.023, +0.016], p=1.000 | 0.748 ± 0.023<br>Δ -0.020 [-0.047, +0.004], p=0.299 |
| intersection of scopes | 0.764 ± 0.005<br>Δ -0.008 [-0.027, +0.011], p=0.859 | 0.761 ± 0.004<br>Δ -0.007 [-0.028, +0.017], p=1.000 | 0.743 ± 0.005<br>Δ -0.022 [-0.041, -0.004], p=0.037 | 0.771 ± 0.005<br>Δ +0.002 [-0.023, +0.028], p=1.000 |
| no consolidation: all annotations | 0.777 ± 0.009<br>Δ +0.005 [-0.011, +0.020], p=0.859 | 0.776 ± 0.006<br>Δ +0.007 [-0.010, +0.027], p=1.000 | 0.765 ± 0.007<br>Δ +0.000 [-0.014, +0.014], p=1.000 | 0.774 ± 0.014<br>Δ +0.006 [-0.015, +0.028], p=1.000 |
| no consolidation: one random annotator | 0.720 ± 0.057<br>Δ -0.053 [-0.091, -0.020], p=0.003 | 0.712 ± 0.059<br>Δ -0.056 [-0.099, -0.020], p=0.014 | 0.708 ± 0.053<br>Δ -0.057 [-0.094, -0.025], p=0.000 | 0.719 ± 0.062<br>Δ -0.050 [-0.093, -0.012], p=0.040 |
| agreed items only | 0.694 ± 0.006<br>Δ -0.079 [-0.100, -0.059], p=0.000 | 0.691 ± 0.009<br>Δ -0.077 [-0.096, -0.058], p=0.000 | 0.676 ± 0.012<br>Δ -0.089 [-0.111, -0.069], p=0.000 | 0.701 ± 0.012<br>Δ -0.068 [-0.090, -0.045], p=0.000 |

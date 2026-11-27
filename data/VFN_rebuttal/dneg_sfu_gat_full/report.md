# Four interviews: negation detection with D-NEG and transcription quality of CrisperWhisper

## What was done

- **Data:** all sentences of interviews **2, 14, 15 and 36**: 416 sentences (105, 128, 54
  and 129), after removing exact and near-duplicate sentences within these interviews. Every
  sentence was annotated independently by the same two annotators (cue and scope). 68
  sentences contain a negation (79 negations after consolidation).
- **Models:** the published German D-NEG models trained on the SFU Review corpus, graph
  attention (GAT) variant: `D-NEG/cue-gat-de-sfu` and `D-NEG/scope-gat-de-sfu`. They were used
  as published, without training on our data (out-of-domain). All 416 sentences are test
  data.
- **Cue detection:** predicts the negation cue words of every sentence.
- **Scope detection (gold cues given):** for each annotator, the model gets that annotator's
  cues and predicts the scope of each of their negations. The predicted scope words are joined
  per sentence and compared with that annotator's scope words in the sentence. Every sentence
  counts; a sentence without an annotated negation has no scope on either side. Cue words are
  never counted as scope.
- **Gold:** both annotations of every sentence, each annotator separately and pooled. This
  needs no consolidation and is directly comparable with the agreement between the two
  annotators (the upper bound). For reference, scores against the consolidated gold are also
  given (cue: union of both annotators, scope: Dawid–Skene).
- **Metrics:** word-level micro precision, recall and F1, and word-level Cohen's κ and
  Krippendorff's α (nominal), computed over every word of all 416 sentences.
- **Seeds:** none, because inference with a fixed published model is deterministic.
- Script: `psrc/dneg_sfu_eval.py 36 14 2 15 --reference data/VFN_rebuttal/aggregated/reference.jsonl
  --sample data/neg_samples/neg_anno_interviews_36_14_2_15.csv`. All numbers, including the
  per-negation and end-to-end scope variants, are in `metrics.json` in this folder;
  per-sentence predictions in `predictions.jsonl`.

## Results

### Cue detection

| gold | P | R | F1 | κ (Cohen) | α (Krippendorff) |
|---|---|---|---|---|---|
| **individual annotators (pooled)** | 0.955 | 0.656 | **0.778** | **0.774** | **0.774** |
| annotator A | 0.982 | 0.701 | 0.818 | 0.815 | 0.815 |
| annotator B | 0.927 | 0.614 | 0.739 | 0.735 | 0.734 |
| consolidated gold (union) | 0.982 | 0.593 | 0.740 | 0.735 | 0.735 |
| *human agreement (annotator vs. annotator)* | 0.863 | 0.863 | *0.863* | *0.860* | *0.860* |

### Scope detection (gold cues given, all sentences)

| gold | P | R | F1 | κ (Cohen) | α (Krippendorff) |
|---|---|---|---|---|---|
| **individual annotators (pooled)** | 0.765 | 0.318 | **0.450** | **0.413** | **0.405** |
| annotator A | 0.818 | 0.336 | 0.476 | 0.438 | 0.429 |
| annotator B | 0.703 | 0.298 | 0.418 | 0.383 | 0.376 |
| consolidated gold (Dawid–Skene) | 0.728 | 0.350 | 0.473 | 0.437 | 0.432 |
| *human agreement (annotator vs. annotator)* | 0.803 | 0.803 | *0.803* | *0.780* | *0.780* |

For human agreement, each annotator uses their own cues. Annotators are pseudonymised.

### Transcription: CrisperWhisper against a human-corrected transcription

CrisperWhisper transcripts of the same four interviews, compared with one human-corrected
transcription.

| System | WER [95% CI] | CER | Interviewer | Interviewee | Verbatim | Del. | Ins. | Neg. cue | Number | ja/nein | Ins./h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CrisperWhisper† (the prefill) | 8.3 [5.5–10.5] | 6.5 | 8.4 | 8.1 | 10.1 | 4.7 | 1.2 | 86.9 | 83.9 | 72.4 | 1.8 |

All values in %; lower is better except for recall. *WER*: word error rate without filled
pauses; *CER*: character error rate; *Interviewer*/*Interviewee*: WER on the interviewer's
and the interviewee's recordings; *Verbatim*: WER with filled pauses kept; *Del.*/*Ins.*:
deletions/insertions relative to the reference length; *Neg. cue*/*Number*: recall of
negation cues and number words; *ja/nein*: recall of "ja" and "nein"; *Ins./h*: inserted
passages of at least five words per hour of audio. †The reference was post-edited from this
transcript and is shown for reference only.

## Summary

- **Cues:** the out-of-domain SFU model reaches F1 0.778 (κ 0.774), against 0.863 (κ 0.860)
  human agreement on the same sentences. Its precision is high (0.96), but it misses about a
  third of the cue words the annotators marked (recall 0.66).
- **Scopes:** much weaker. Even with the gold cues given, κ is 0.413 against 0.780 human
  agreement. The model marks scopes far too short (recall 0.32), so negation scopes in spoken
  interview German differ clearly from SFU product reviews.

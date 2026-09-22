# Corpus review

A small annotation/fix website for the dataset paper, with two independent
tracks:

- **Sentences** — negation cue/scope labeling, text only, no audio. The full
  1,422-sentence stratified sample from
  `../data/neg_samples/neg_anno_annotation_items.csv` (built by
  `psrc/main_utils/create_neg_anno_sample.py`, see `SAMPLING_MANIFESTO.md`
  next to it) — deduplicated, interview/speaker-blinded, and shown in its
  intended `presentation_order`. This is a from-scratch annotation pass: the
  D-NEG tagger's `negation` table isn't read at all, so there's no prefill
  and no anchoring on its predictions. Click a word for the cue, click another
  for its scope — an arrow is drawn
  from cue to scope. The cue/scope buttons pick what the *next* click
  assigns (auto-advances cue → scope after the first cue word, the common
  case, but stays manually switchable for a multi-word cue or another scope
  word). A sentence can hold more than one negation (`+ negation`), and
  scope is **not exclusive** — the same word can be scope for several cues
  at once (drawn as stacked underlines, one per cue's color), so two
  coordinated negations sharing a scope don't have to fight over it. "No
  negation" and "transcript is garbled" are both explicit answers.
- **Transcript** — ASR correction. One annotator gets one whole audio file
  (one (experiment, role) recording) and fixes the reference transcript
  against it, with the existing CrisperWhisper transcript pre-filled as a
  starting point rather than transcribing from scratch. Every document goes
  to exactly one annotator (no overlap). Editing is at the *sentence/line*
  level — each line is one normal editable paragraph (click in, select,
  retype, paste — not word by word), and a permanent "+ add line" bar sits
  before/after every line (including the very top and bottom) to insert a
  whole missing line. The page also shows a waveform (decoded client-side
  via the Web Audio API — no library, and the same fetch also becomes the
  `<audio>` source, so the file is only downloaded once) with a live
  playhead, so silences are easy to spot and skip: click or drag on it to
  seek. Lines are timestamped (from the original words in that sentence
  span), so playback highlights and auto-scrolls to the current line.

## Coverage

The two tracks have **separate rosters** (`NEGATION_ANNOTATORS`,
`TRANSCRIPT_ANNOTATORS`) — someone can be on one, the other, or both. The
login screen offers the union of both; whichever track(s) a name isn't on
are hidden from its nav entirely rather than just showing an empty queue.

Sentences are always double-covered, by exactly one of the three pairs
{A,B}, {B,C}, {C,A} over `NEGATION_ANNOTATORS` — cycled by `sent_idx`
(`presentation_order`) so the 1,422 sentences split exactly evenly
(474/474/474, i.e. 948 sentences per annotator), not just approximately via a
hash. Still a pure
function of the sentence's position — no assignment table, nothing to keep
in sync (`store.sentence_pair`). This 3-way split only makes sense for
exactly 3 people, so `NEGATION_ANNOTATORS` must stay a 3-person roster.
Documents are single-covered by a hash of the document id over
`TRANSCRIPT_ANNOTATORS` (`overlap=1`, `store.assigned_annotators`) — any
roster size works there. Experiments in `config.EXCLUDED_DOCUMENT_EIDS` are
dropped from the document pool entirely (currently 07 and 14 — already
transcribed outside this tool, by Patrick and Leon respectively). The Progress tab reports per-track, per-annotator counts and
pairwise Cohen's kappa (word-level cue/scope presence, over
`NEGATION_ANNOTATORS`) for the sentence track.

## Architecture

Two separate SQLite databases, and two separate run contexts:

- **Offline, run locally** (`build_cache.py`) — needs SurrealDB credentials
  (from `neo/config.py`) for the documents half only. Pulls every `Player`
  whose experiment is `Experiment.validInterview = true` (27 of the 34
  experiments in the DB — same restriction `create_neg_anno_sample.py`
  already applies for the sentence CSV), then that player's full `Word` list
  and splits it into sentences for the transcript track; reads the 1,422-row
  `../data/neg_samples/neg_anno_annotation_items.csv` for the sentence
  track. Writes `data/predicted.sqlite` with two tables: `documents` (one
  row per (experiment, role); both the raw per-word reference and a
  pre-grouped per-line view) and `sentences` (all 1,422 rows from the CSV,
  blank `predicted_json`). Nothing here needs to run inside the hosted
  container.
- **Hosted** (`server.py`, a Flask JSON API, + the plain HTML/CSS/JS in
  `static/`) — reads `data/predicted.sqlite` (baked into the image) and
  writes `state/annotations.sqlite` (a mounted, persistent volume). Only
  needs the local WAVs (mounted read-only) to serve document audio.

```
build_cache.py  --[reads]-->  SurrealDB (Player, Word)
                --[reads]-->  ../data/neg_samples/neg_anno_annotation_items.csv
                --[writes]->  data/predicted.sqlite     (read-only, baked into image)
                                 documents: full per-(eid,role) word list
                                 sentences: all 1,422 rows from the CSV, in presentation_order

server.py       --[reads]-->  data/predicted.sqlite
                --[reads]-->  transcription_output/*/{role}.wav   (mounted, ro)
                --[read/write]-> state/annotations.sqlite          (mounted volume)
                                   annotations: sentence submissions
                                   transcripts: document corrections
```

## Setup

```bash
# once, and again whenever the transcripts or neg_samples CSV change:
pip install surrealdb   # already in the repo's main env
python neo/negation/faces-dataset-pre-study/review/build_cache.py

# local dev, no docker:
pip install -r neo/negation/faces-dataset-pre-study/review/requirements.txt
cd neo/negation/faces-dataset-pre-study/review && python server.py   # http://localhost:8000

# hosted:
docker compose up --build -d
```

Configure via environment variables (see `config.py`):

| Variable | Default | Purpose |
|---|---|---|
| `NEGATION_ANNOTATORS` | `Leon,Patrick,Andy` | sentence-track roster — must stay exactly 3 (see Coverage) |
| `TRANSCRIPT_ANNOTATORS` | `Leon,Patrick,Daniel,Mevlüt,Maxim` | transcript-track roster — any size |
| `TRANSCRIPTS_DIR` | `transcription_output/` | where `<role>.wav` lives |
| `REVIEW_DATA_DIR` | `./data` | holds `predicted.sqlite` |
| `REVIEW_STATE_DIR` | `./state` | holds `annotations.sqlite` |

The sentence sample itself (which 1,422 sentences, in what order) is fixed by
`../data/neg_samples/neg_anno_annotation_items.csv` — re-run
`create_neg_anno_sample.py` (see `SAMPLING_MANIFESTO.md`) to change it, then
re-run `build_cache.py`.

## Data model

`data/predicted.sqlite`:
- `documents`: `id` (`"<eid>_<role>"`), `eid`, `role`, `words_json`
  (`[{i, text, start, end}]`, WAV-relative seconds, the raw per-word
  reference — currently unused by the frontend, kept for any future
  word-level need e.g. WER), `lines_json` (`[{start, end, text}]`, one entry
  per sentence — what the Transcript page actually reads/edits).
- `sentences`: `id` (the CSV's `item_uuid`), `role` (`speaker_role`),
  `sent_idx` (`presentation_order`), `word_start` (always `0`), `word_end`
  (word count), `words_json` (`[{i, text}]`, a whitespace split of the CSV's
  `text` — no timestamps, this page has no audio), `predicted_json` (always
  `"[]"`). No `eid`/interview id — the CSV is deliberately blinded to that.

`state/annotations.sqlite`:
- `annotations`: one row per `(sentence_id, annotator)`, upserted on
  resubmit — `groups_json` (`[{cue: [i...], scope: [i...]}, ...]`, indices
  may repeat across groups since scope isn't exclusive), `no_negation`,
  `garbled`, `note`, `updated_at`.
- `transcripts`: one row per `(doc_id, annotator)`, upserted on save —
  `lines_json` (the corrected `[{start?, end?, text}]`; inserted lines omit
  `start`/`end`), `note`, `done` (annotator-set "fully reviewed" flag),
  `updated_at`.

## Identity

The login screen is a name picked from the union of both rosters, cached in the browser's
`localStorage` so it isn't asked again on reload. It is not an auth system —
anyone with the URL and a plausible name can submit as anyone. Fine for a
handful of known collaborators; don't put this on the open internet without
adding real auth first.

## Reporting for the paper

`GET /api/progress` (both tracks) and `GET /api/agreement` (sentence-track
pairwise Cohen's kappa) are also rendered on the Progress tab. Pull those
once annotation is far enough along; there's no built-in adjudication view —
with 3 annotators and 2-of-3 overlap on sentences, a disagreement is two
people vs. nobody, easy to eyeball from an export of `annotations.sqlite`.

The `double_annotate` column of the sample CSV (a 10% subset planned in
`SAMPLING_MANIFESTO.md`) is not used by this app: every sentence is
double-covered as described under Coverage. The agreement figures and the
consolidated reference annotation reported in the paper are not taken from
`/api/agreement`; they come from the offline scripts in `psrc/main_utils/`
(`export_negation_conll.py`, `negation_agreement.py`,
`aggregate_negation_annotations.py`, documented in `NEGATION_CONLL.md`),
which also exclude annotations flagged as garbled.

### Feeding annotations into VR_NEG_FACES

```bash
# offline, needs SurrealDB credentials (neo/config.py):
python neo/negation/faces-dataset-pre-study/review/export_to_negation_mapping.py \
    [--annotations path/to/annotations.sqlite] [--out negation_mapping.json]

# pure local read, no SurrealDB needed:
python neo/negation/faces-dataset-pre-study/review/read_transcript_submissions.py \
    [--annotations path/to/annotations.sqlite]
```

`export_to_negation_mapping.py` turns every submitted sentence-track
annotation with at least one negation group into the same shape the old
D-NEG pipeline wrote to SurrealDB's `negation` table — `cue_tokens`/
`scope_tokens` referencing real `Word` records — which is what
`VR_NEG_FACES/src/main_utils/dataset_creation.py`'s `select_words`/
`select_contexts` consume to pull VR motion-capture context around each
labeled word. Since a sentence's `item_uuid` is blinded (no interview/word
ids) in the sample the app actually annotates from, it re-resolves each
sentence's words by joining back through the unblinded master sample
(`../data/neg_samples/neg_anno_sample.csv`) to get `(interview_id, role)`,
then locating the sentence text as a substring of that (experiment, role)'s
full `Word` stream — reported and skipped, not guessed at, if that text
isn't a *unique* substring. Sub-word cue/scope spans collapse to whole-word
membership, same as the kappa computation already does. `cue_tokens`/
`scope_tokens` are plain `{timestamp, player_eid, player_role, word_index}`
objects rather than a stringified record id — the SDK's `str(RecordID)`
doesn't round-trip for this composite id — and the script asserts the
round trip (components -> `RecordID` -> a real Word actually in the DB)
before writing anything out.

`read_transcript_submissions.py` diffs every transcript-track submission
against its reference transcript and classifies each line as unchanged,
edited, cleared ("not said"), inserted, or removed — confirming
`transcripts.lines_json` is readable end-to-end without needing SurrealDB.

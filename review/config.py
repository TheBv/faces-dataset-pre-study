"""App-only settings: paths, annotator roster, overlap.

SurrealDB credentials live in neo/config.py and are only needed by
build_cache.py (run offline, once per data refresh — not inside the hosted
container, see README.md).
"""
import os
from pathlib import Path

REVIEW_DIR = Path(__file__).resolve().parent
# Locally this is neo/negation/faces-dataset-pre-study/review -> repo root.
# Inside the Docker image the files are flattened into /app with no such
# ancestor, but that's fine — the container always sets TRANSCRIPTS_DIR
# explicitly, so this fallback is never actually used there.
REPO_ROOT = REVIEW_DIR.parents[3] if len(REVIEW_DIR.parents) > 3 else REVIEW_DIR

# Baked into the Docker image at build time — rebuilt by build_cache.py.
DATA_DIR = Path(os.environ.get("REVIEW_DATA_DIR", REVIEW_DIR / "data"))
PREDICTED_DB = DATA_DIR / "predicted.sqlite"

# Mounted as a writable volume — live annotation state, never touched by the image build.
STATE_DIR = Path(os.environ.get("REVIEW_STATE_DIR", REVIEW_DIR / "state"))
ANNOTATIONS_DB = STATE_DIR / "annotations.sqlite"

TRANSCRIPTS_DIR = Path(os.environ.get("TRANSCRIPTS_DIR", REPO_ROOT / "transcription_output"))

# Negation cue/scope needs exactly 3 people — store.sentence_pair's even
# 3-way {A,B}/{B,C}/{C,A} split only makes sense for that roster size.
NEGATION_ANNOTATORS = [n.strip() for n in os.environ.get(
    "NEGATION_ANNOTATORS", "Leon,Patrick,Andy"
).split(",") if n.strip()]

TRANSCRIPT_ANNOTATORS = [n.strip() for n in os.environ.get(
    "TRANSCRIPT_ANNOTATORS", "Leon,Patrick,Daniel,Mevlüt,Maxim"
).split(",") if n.strip()]

# Login roster: everyone who does at least one track, in first-seen order.
ANNOTATORS = list(dict.fromkeys(NEGATION_ANNOTATORS + TRANSCRIPT_ANNOTATORS))

# Experiments 07 and 14 were already transcribed outside this tool (by Patrick
# and Leon respectively) — excluded from the transcript-correction pool
# entirely rather than reassigned.
EXCLUDED_DOCUMENT_EIDS = {7, 14}

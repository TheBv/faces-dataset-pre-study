"""JSON API + static file server for the review app.

Two tracks, each its own page on the frontend (static/):
  sentences  negation cue/scope labeling on a random sample of primitively
             split sentences, text only, no audio.
  documents  transcript correction — one annotator gets one whole audio file
             and fixes the reference transcript against it.

All state lives in SQLite (store.py).
"""
import json

from flask import Flask, Response, jsonify, request, send_file, send_from_directory

import config
import store

app = Flask(__name__, static_folder="static", static_url_path="")
store.init_annotations_db()


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/annotators")
def annotators():
    return jsonify({
        "all": config.ANNOTATORS,
        "negation": config.NEGATION_ANNOTATORS,
        "transcript": config.TRANSCRIPT_ANNOTATORS,
    })


def _require_annotator():
    name = request.args.get("annotator", "")
    return name if name in config.ANNOTATORS else None


# ---------- sentences (negation cue/scope, text only) ----------

def _sentence_payload(row, annotator: str) -> dict:
    words = json.loads(row["words_json"])
    prior = store.get_submission(row["id"], annotator) if annotator else None
    if prior:
        groups, no_negation, garbled, note = (
            json.loads(prior["groups_json"]), bool(prior["no_negation"]),
            bool(prior["garbled"]), prior["note"],
        )
    else:
        groups, no_negation, garbled, note = json.loads(row["predicted_json"]), False, False, ""
    return {
        "id": row["id"], "role": row["role"], "sent_idx": row["sent_idx"],
        "words": words, "groups": groups, "no_negation": no_negation, "garbled": garbled,
        "note": note,
    }


@app.get("/api/queue")
def queue():
    annotator = _require_annotator()
    if not annotator:
        return jsonify({"error": "unknown annotator"}), 400
    skip = {s for s in request.args.get("skip", "").split(",") if s}
    pending = store.queue_for(annotator, skip=skip)
    summary = store.progress_summary().get(annotator, {"assigned": 0, "done": 0})
    if not pending:
        return jsonify({"done": True, "summary": summary})
    return jsonify({
        "done": False, "summary": summary, "remaining": len(pending),
        "sentence": _sentence_payload(pending[0], annotator),
    })


@app.post("/api/submit")
def submit():
    body = request.get_json(force=True) or {}
    annotator = body.get("annotator", "")
    sentence_id = body.get("sentence_id", "")
    if annotator not in config.ANNOTATORS:
        return jsonify({"error": "unknown annotator"}), 400
    if store.get_sentence(sentence_id) is None:
        return jsonify({"error": "unknown sentence"}), 400

    no_negation = bool(body.get("no_negation"))
    groups = [] if no_negation else (body.get("groups") or [])
    for g in groups:
        if not g.get("cue"):
            return jsonify({"error": "every negation group needs at least one cue word"}), 400

    store.save_annotation(
        sentence_id, annotator, groups, no_negation,
        bool(body.get("garbled")), body.get("note", ""),
    )
    return jsonify({"ok": True})


# ---------- documents (transcript correction, with audio) ----------

@app.get("/api/documents")
def documents():
    annotator = _require_annotator()
    if not annotator:
        return jsonify({"error": "unknown annotator"}), 400
    return jsonify(store.documents_for(annotator))


@app.get("/api/document/<doc_id>")
def document(doc_id):
    annotator = _require_annotator()
    row = store.get_document(doc_id)
    if row is None:
        return jsonify({"error": "not found"}), 404
    if annotator and store.assigned_annotator_for_document(doc_id) != annotator:
        return jsonify({"error": "not assigned to you"}), 403

    prior = store.get_transcript_submission(doc_id, annotator) if annotator else None
    reference_lines = json.loads(row["lines_json"])
    if prior:
        lines, note, done = json.loads(prior["lines_json"]), prior["note"], bool(prior["done"])
    else:
        lines, note, done = reference_lines, "", False

    return jsonify({
        "id": row["id"], "eid": row["eid"], "role": row["role"],
        "reference_lines": reference_lines,
        "lines": lines,
        "note": note, "done": done,
        "audio_url": f"/api/doc_audio/{row['id']}",
    })


@app.get("/api/doc_audio/<doc_id>")
def doc_audio(doc_id):
    row = store.get_document(doc_id)
    if row is None:
        return jsonify({"error": "not found"}), 404
    wav_path = config.TRANSCRIPTS_DIR / f"experiment_{row['eid']:02d}" / f"{row['role'].lower()}.wav"
    if not wav_path.exists():
        return jsonify({"error": "wav missing"}), 404
    return send_file(wav_path, mimetype="audio/wav")


@app.post("/api/doc_submit")
def doc_submit():
    body = request.get_json(force=True) or {}
    annotator = body.get("annotator", "")
    doc_id = body.get("doc_id", "")
    if annotator not in config.ANNOTATORS:
        return jsonify({"error": "unknown annotator"}), 400
    if store.get_document(doc_id) is None:
        return jsonify({"error": "unknown document"}), 400
    if store.assigned_annotator_for_document(doc_id) != annotator:
        return jsonify({"error": "not assigned to you"}), 403

    lines = body.get("lines") or []
    for line in lines:
        if "text" not in line:
            return jsonify({"error": "each line needs 'text'"}), 400

    store.save_transcript(doc_id, annotator, lines, body.get("note", ""), bool(body.get("done")))
    return jsonify({"ok": True})


# ---------- progress (both tracks) ----------

@app.get("/api/progress")
def progress():
    return jsonify({
        "sentences": store.progress_summary(),
        "documents": store.transcript_progress_summary(),
    })


@app.get("/api/agreement")
def agreement():
    return jsonify(store.pairwise_agreement())


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)

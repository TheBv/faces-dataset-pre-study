"""Join consolidated negation annotations back to their source interviews.

Inputs:
  data/neg_annotations/aggregated/reference.jsonl  (consolidated, keyed by sentence_id)
  data/neg_samples/neg_anno_sample.csv             (sampling metadata, keyed by item_uuid)

Outputs (data/neg_corpus/):
  negation_corpus.jsonl  one record per sentence, full detail
  negation_corpus.csv    flat view, one row per sentence
  by_interview/<id>.jsonl  sentences of one interview in transcript order
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'

META_FIELDS = [
    'speaker_role', 'speaker_id', 'sentence_index_within_role', 'position_stratum',
    'primary_turn_index_within_role', 'source_turn_indices_within_role',
    'source_turn_indices_within_interview', 'source_turn_ids', 'source_chunk_ids',
    'cross_turn_sentence', 'reconstruction', 'previous_turn_role', 'previous_turn_text',
    'following_turn_role', 'following_turn_text',
]
LIST_FIELDS = {'source_turn_indices_within_role', 'source_turn_indices_within_interview',
               'source_turn_ids', 'source_chunk_ids'}
BOOL_FIELDS = {'cross_turn_sentence'}
INT_FIELDS = {'speaker_id', 'sentence_index_within_role', 'position_stratum',
              'primary_turn_index_within_role'}

def parse_meta(row: dict) -> dict:
    out = {}
    for f in META_FIELDS:
        v = row.get(f, '')
        if f in LIST_FIELDS:
            v = ast.literal_eval(v) if v else []
        elif f in BOOL_FIELDS:
            v = v == 'True'
        elif f in INT_FIELDS:
            v = int(v) if v not in ('', None) else None
        out[f] = v
    return out

def build_record(ref: dict, row: dict) -> dict:
    tokens = ref['tokens']
    negations = []
    for g in ref['groups']:
        cue, scope = g['cue_indices'], g['scope_indices']
        negations.append({
            'cue_indices': cue,
            'cue_tokens': [tokens[i] for i in cue],
            'scope_indices': scope,
            'scope_tokens': [tokens[i] for i in scope],
            'scope_decision': g.get('scope_decision'),
            'alignment': g.get('alignment'),
            'n_sources': len(g.get('sources', [])),
            'disputed_scope_indices': g.get('disputed_scope_indices', []),
        })
    return {
        'interview_id': int(row['interview_id']),
        'split': ref['split'],
        'sentence_id': ref['sentence_id'],
        **parse_meta(row),
        'text': row['text'],
        'tokens': tokens,
        'has_negation': bool(negations),
        'negations': negations,
        'annotators': [a['annotator'] for a in ref['annotations']],
        'garbled_by': [a['annotator'] for a in ref['annotations'] if a.get('garbled')],
    }

def sort_key(r: dict):
    turns = r['source_turn_indices_within_interview'] or [10**9]
    return (r['interview_id'], min(turns), r['speaker_role'], r['sentence_index_within_role'] or 0)

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--reference', type=Path, default=DATA / 'neg_annotations/aggregated/reference.jsonl')
    ap.add_argument('--sample', type=Path, default=DATA / 'neg_samples/neg_anno_sample.csv')
    ap.add_argument('--out', type=Path, default=DATA / 'neg_corpus')
    args = ap.parse_args()

    sample = {r['item_uuid']: r for r in csv.DictReader(args.sample.open(encoding='utf-8'))}
    refs = [json.loads(l) for l in args.reference.open(encoding='utf-8') if l.strip()]

    missing = [r['sentence_id'] for r in refs if r['sentence_id'] not in sample]
    if missing:
        raise SystemExit(f'{len(missing)} annotated sentences not found in sample, e.g. {missing[:3]}')
    for r in refs:
        row = sample[r['sentence_id']]
        if r['split'] != row['split'] or r['tokens'] != row['text'].split():
            raise SystemExit(f"split/text mismatch for {r['sentence_id']}")

    records = sorted((build_record(r, sample[r['sentence_id']]) for r in refs), key=sort_key)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'negation_corpus.jsonl').open('w', encoding='utf-8') as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')

    by_iv = args.out / 'by_interview'
    by_iv.mkdir(exist_ok=True)
    for old in by_iv.glob('*.jsonl'):
        old.unlink()
    for rec in records:
        with (by_iv / f"{rec['interview_id']}.jsonl").open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')

    cols = ['interview_id', 'split', 'sentence_id', 'speaker_role', 'speaker_id',
            'source_turn_indices_within_interview', 'sentence_index_within_role', 'text',
            'has_negation', 'n_negations', 'cues', 'scopes', 'scope_decisions', 'annotators', 'garbled_by']
    with (args.out / 'negation_corpus.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for rec in records:
            negs = rec['negations']
            w.writerow({
                **{c: rec[c] for c in cols[:8]},
                'source_turn_indices_within_interview': json.dumps(rec['source_turn_indices_within_interview']),
                'has_negation': rec['has_negation'],
                'n_negations': len(negs),
                'cues': ' | '.join(' '.join(n['cue_tokens']) for n in negs),
                'scopes': ' | '.join(' '.join(n['scope_tokens']) for n in negs),
                'scope_decisions': ' | '.join(str(n['scope_decision']) for n in negs),
                'annotators': ';'.join(rec['annotators']),
                'garbled_by': ';'.join(rec['garbled_by']),
            })

    n_iv = len({r['interview_id'] for r in records})
    n_pos = sum(r['has_negation'] for r in records)
    print(f'{len(records)} sentences from {n_iv} interviews ({n_pos} with negation) -> {args.out}')

if __name__ == '__main__':
    main()

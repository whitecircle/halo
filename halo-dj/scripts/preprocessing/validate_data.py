"""Report quality and possible split contamination; never silently filter evaluation."""
import argparse
import json
from collections import Counter
from pathlib import Path
from scripts.common import conversations, normalize, read_jsonl, write_json

def contamination(left: list[dict], right: list[dict]) -> dict:
    def keys(rows: list[dict], field: str) -> set:
        return {t[field] for d in rows for t in d['tracks'].values() if t.get(field)}
    def requests(rows: list[dict]) -> set:
        return {normalize(t['user_query']) for d in rows for t in d['turns'] if t['user_query']}
    def shingles(rows: list[dict]) -> dict:
        result = {}
        for d in rows:
            text = normalize(' '.join(t['user_query'] for t in d['turns']))
            words = text.split()
            result[d['id']] = {tuple(words[i:i+3]) for i in range(len(words)-2)}
        return result
    near = []
    left_shingles, right_shingles = shingles(left), shingles(right)
    for aid, a in left_shingles.items():
        for bid, b in right_shingles.items():
            score = len(a & b) / len(a | b) if a and b else 0
            if score >= .8:
                near.append({'left': aid, 'right': bid, 'jaccard': score})
    return {'conversation_id_overlap': sorted({d['id'] for d in left} & {d['id'] for d in right}),
        'track_id_overlap': len(keys(left, 'track_ids') & keys(right, 'track_ids')),
        'canonical_track_overlap': len(keys(left, 'track_canonical_ids') & keys(right, 'track_canonical_ids')),
        'track_cluster_overlap': len(keys(left, 'track_cluster_ids') & keys(right, 'track_cluster_ids')),
        'normalized_request_overlap': len(requests(left) & requests(right)), 'near_duplicate_conversations': near,
        'method': 'NFKC/casefold request equality; conversation word-trigram Jaccard >=0.8. Heuristic, not semantic proof.'}

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['dev', 'train', 'val', 'test'], default='dev')
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    base = args.data_dir or Path('data/processed') / args.split
    rows = read_jsonl(base / 'catalogue.jsonl')
    mb, ab = read_jsonl(base / 'musicbrainz.jsonl'), read_jsonl(base / 'acousticbrainz.jsonl')
    prefs = read_jsonl(base / 'preferences.jsonl')
    if any(row.get('split') != args.split for group in (rows, mb, ab, prefs) for row in group):
        parser.error('Input directory contains records from a different split')
    n = len(rows)
    expected_ids = {r['track_id'] for r in rows}
    report = {'split': args.split, 'total_tracks': n,
        'unique_artists': len({normalize(a) for r in rows for a in r['artist']}),
        'missing_enrichment_rows': {'musicbrainz': sorted(expected_ids - {r['track_id'] for r in mb}), 'acousticbrainz': sorted(expected_ids - {r['track_id'] for r in ab})},
        'duplicate_ids': n - len({r['track_id'] for r in rows}),
        'duplicate_normalized_title_artists': n - len({(normalize(r['title'] or ''), tuple(sorted(normalize(a) for a in r['artist']))) for r in rows}),
        'missing_percent': {k: round(100 * sum(r.get(k) is None or r.get(k) == [] or r.get(k) == '' for r in rows) / n, 2) if n else None for k in ('title', 'artist', 'album', 'mbid', 'duration_ms', 'release_year', 'genres', 'moods', 'bpm', 'danceability', 'energy', 'language', 'explicit')},
        'musicbrainz_status': dict(Counter(r['status'] for r in mb)),
        'musicbrainz_match_rate': sum(r['status'] == 'matched' for r in mb) / n if n else None,
        'acousticbrainz_status': dict(Counter(r['status'] for r in ab)),
        'acousticbrainz_coverage': sum(r['status'] == 'available' for r in ab) / n if n else None,
        'preferences_scope': 'all turns in selected split; catalogue is limited sample',
        'positive': sum(len(p['original_turn']['liked_results']) for p in prefs),
        'negative': sum(len(p['original_turn']['disliked_results']) for p in prefs),
        'ambiguous_matches': [r['track_id'] for r in mb if r['status'] in ('ambiguous', 'review')],
        'invalid_records': [r['track_id'] for r in rows if not r['title'] or not r['artist'] or (r['duration_ms'] is not None and r['duration_ms'] <= 0)],
        'dev_vs_test': contamination(conversations('dev'), conversations('test')),
        'train_vs_val': contamination(conversations('train'), conversations('val')),
        'publication_ready': False,
        'publication_gate': 'Review and resolve request/conversation overlap, audit near duplicates, retain official test, and review source attribution before publication.'}
    write_json(args.report or Path('reports') / f'validation_{args.split}.json', report)
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()

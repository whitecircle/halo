"""Export existing MusicBrainz candidates for manual review without network access."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from scripts.collection.matching import POLICY_VERSION, decide, rank
from scripts.common import read_jsonl, write_json

def review_rows(tracks: list[dict], matches: list[dict]) -> tuple[list[dict], list[dict]]:
    by_id = {row['track_id']: row for row in matches}
    csv_rows, decisions = [], []
    for track in tracks:
        previous = by_id.get(track['track_id'], {})
        recordings = [candidate['recording'] for candidate in previous.get('candidates', [])]
        if previous.get('metadata') and not any(recording['id'] == previous['metadata']['id'] for recording in recordings):
            recordings.append(previous['metadata'])
        candidates = rank(track, recordings)
        complete = previous.get('search_complete', False)
        proposed = decide(candidates, complete)
        decisions.append({'track_id': track['track_id'], 'previous_status': previous.get('status', 'not_collected'),
            'previous_mbid': previous.get('mbid'), 'policy_suggestion': proposed,
            'search_completeness_known': 'search_complete' in previous,
            'policy_version': POLICY_VERSION, 'candidate_count': len(candidates)})
        for index, candidate in enumerate(candidates or [None], 1):
            recording = candidate['recording'] if candidate else {}
            reasons = candidate['review_reasons'][:] if candidate else ['no_candidates']
            if not complete:
                reasons.append('search_completeness_not_confirmed')
            csv_rows.append({'track_id': track['track_id'], 'split': track['split'],
                'source_title': track.get('title'), 'source_artists': ' | '.join(track.get('artists', [])),
                'source_album': track.get('album'), 'previous_status': previous.get('status', 'not_collected'),
                'previously_selected': bool(candidate and candidate['mbid'] == previous.get('mbid')),
                'policy_suggestion': proposed, 'rank': index if candidate else '',
                'candidate_mbid': recording.get('id', ''), 'candidate_title': recording.get('title', ''),
                'candidate_artists': ' | '.join(c['artist'].get('name', '') for c in recording.get('artist-credit', []) if isinstance(c, dict) and 'artist' in c),
                'candidate_albums': ' | '.join(sorted({release['title'] for release in recording.get('releases', []) if release.get('title')})),
                'disambiguation': recording.get('disambiguation', ''), 'duration_ms': recording.get('length'),
                'confidence': candidate['confidence'] if candidate else '', 'reasons': ' | '.join(reasons),
                'recording_url': 'https://musicbrainz.org/recording/' + recording['id'] if recording.get('id') else '',
                'decision': '', 'notes': ''})
    return csv_rows, decisions

def spreadsheet_cell(value: object) -> object:
    if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')):
        return "'" + value
    return value

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data/processed/dev'))
    parser.add_argument('--output-dir', type=Path, default=Path('reports/musicbrainz_review'))
    args = parser.parse_args()
    csv_path = args.output_dir / 'candidates.csv'
    summary_path = args.output_dir / 'summary.json'
    if csv_path.exists() or summary_path.exists():
        parser.error('Review files already exist; choose a new --output-dir to preserve notes')
    tracks = read_jsonl(args.data_dir / 'sample_tracks.jsonl')
    matches = read_jsonl(args.data_dir / 'musicbrainz.jsonl')
    rows, decisions = review_rows(tracks, matches)
    if not rows:
        parser.error('No sample tracks found')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with csv_path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({key: spreadsheet_cell(value) for key, value in row.items()} for row in rows)
    write_json(summary_path, {'tracks': len(tracks), 'policy_version': POLICY_VERSION,
        'previous_status': dict(Counter(row['previous_status'] for row in decisions)),
        'policy_suggestions': dict(Counter(row['policy_suggestion'] for row in decisions)),
        'decisions': decisions, 'mode': 'offline review only; catalogue and matches unchanged'})
    print(f'Review {len(tracks)} tracks in {csv_path}')

if __name__ == '__main__':
    main()

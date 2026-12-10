"""Extract split-isolated tracks and original per-turn preferences."""
import argparse
import hashlib
import json
from pathlib import Path
from scripts.common import RAW, conversations, normalize, read_jsonl, write_json, write_jsonl

def extract(dialogs: list[dict], split: str) -> tuple[list[dict], list[dict]]:
    tracks, preferences = {}, []
    for dialog in dialogs:
        for identifier, original in dialog['tracks'].items():
            row = tracks.setdefault(identifier, {
                'track_id': identifier, 'title': original.get('track_titles'),
                'artists': original.get('track_artists', []), 'album': original.get('track_release_titles'),
                'normalized_title': normalize(original.get('track_titles') or ''),
                'normalized_artists': [normalize(a) for a in original.get('track_artists', [])],
                'original': original, 'split': split, 'conversation_ids': [], 'source': ['CPCD'],
            })
            row['conversation_ids'].append(dialog['id'])
            if row['original'] != original:
                row.setdefault('metadata_conflicts', []).append(original)
        for index, turn in enumerate(dialog['turns']):
            preferences.append({'conversation_id': dialog['id'], 'turn_index': index,
                'split': split, 'source': 'CPCD', 'label_scope': 'individual_song',
                'context': dialog['turns'][:index], 'original_turn': turn,
                'goal_playlist': dialog['goal_playlist']})
    return sorted(tracks.values(), key=lambda r: r['track_id']), preferences

def select_sample(tracks: list[dict], limit: int, method: str, seed: int) -> list[dict]:
    if limit < 1 or limit > len(tracks):
        raise ValueError(f'limit must be between 1 and {len(tracks)}')
    ordered = sorted(tracks, key=lambda row: row['track_id'])
    if method == 'random':
        ordered.sort(key=lambda row: (hashlib.sha256(f"{seed}:{row['track_id']}".encode()).hexdigest(), row['track_id']))
    elif method != 'first':
        raise ValueError(f'Unknown sampling method: {method}')
    return ordered[:limit]

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['dev', 'train', 'val', 'test'], default='dev')
    parser.add_argument('--limit', type=int, default=50)
    parser.add_argument('--sampling', choices=['first', 'random'], default='first')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    tracks, preferences = extract(conversations(args.split), args.split)
    base = args.output_dir or Path('data/processed') / args.split
    sample = select_sample(tracks, args.limit, args.sampling, args.seed)
    if (base / 'sample_tracks.jsonl').exists() and read_jsonl(base / 'sample_tracks.jsonl') != sample:
        parser.error('This directory contains a different sample; choose a new --output-dir')
    write_jsonl(base / 'tracks.jsonl', tracks)
    write_jsonl(base / 'sample_tracks.jsonl', sample)
    write_jsonl(base / 'preferences.jsonl', preferences)
    source_manifest = RAW.parent / 'manifest.json'
    snapshot = json.loads(source_manifest.read_text(encoding='utf-8')) if source_manifest.exists() else None
    write_json(base / 'sample_manifest.json', {'split': args.split, 'population': len(tracks), 'source_snapshot': snapshot,
        'sample_size': len(sample), 'method': args.sampling, 'seed': args.seed,
        'unit': 'unique CPCD track ID, not canonical recording',
        'algorithm': 'SHA-256(seed:track_id) ascending' if args.sampling == 'random' else 'track_id ascending',
        'track_ids': [row['track_id'] for row in sample]})

if __name__ == '__main__':
    main()

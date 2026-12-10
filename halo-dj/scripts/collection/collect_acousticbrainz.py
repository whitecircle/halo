"""Fetch low/high-level analyses for accepted recording IDs, retaining predictions."""
import argparse
from pathlib import Path
from scripts.common import Client, JsonlAppender, load_checkpoint, read_jsonl, write_jsonl

def accepted_mbid(track: dict) -> str | None:
    return track['mbid'] if track['status'] == 'matched' and track['mbid'] else None

def reusable(previous: dict, track: dict) -> bool:
    """Reuse only a finished row for the same accepted MBID; errors are retried."""
    return (previous.get('status') != 'error'
            and not any(previous.get(level, {}).get('status') == 'error' for level in ('low', 'high'))
            and previous.get('mbid') == accepted_mbid(track))

def collect(client: Client, track: dict, split: str) -> dict:
    mbid = accepted_mbid(track)
    row = {'track_id': track['track_id'], 'mbid': mbid, 'split': split}
    if not mbid:
        row['status'] = 'no_accepted_mbid'
        return row
    for level in ('low', 'high'):
        row[level] = client.get(f'https://acousticbrainz.org/api/v1/{mbid}/{level}-level')
    statuses = [row[k]['status'] for k in ('low', 'high')]
    row['status'] = 'available' if 'ok' in statuses else ('error' if 'error' in statuses else 'missing')
    return row

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['dev', 'train', 'val', 'test'], default='dev')
    parser.add_argument('--data-dir', type=Path)
    args = parser.parse_args()
    base = args.data_dir or Path('data/processed') / args.split
    output = base / 'acousticbrainz.jsonl'
    client = Client('data/raw/acousticbrainz/cache', 'HALO-DJ-Data/0.1 (https://github.com/suhaimz11/halo-dj)')
    # Last row per track, in case the MusicBrainz checkpoint was not compacted by a finished run.
    tracks = list({t['track_id']: t for t in read_jsonl(base / 'musicbrainz.jsonl')}.values())
    if any(track.get('split') != args.split for track in tracks):
        parser.error('MusicBrainz split differs from --split')
    previous = load_checkpoint(output)
    results = {}
    with JsonlAppender(output) as checkpoint:
        for track in tracks:
            old = previous.get(track['track_id'])
            if old and reusable(old, track):
                results[track['track_id']] = old
                continue
            row = collect(client, track, args.split)
            results[track['track_id']] = row
            checkpoint.write(row)
            print(row['track_id'], row['status'], flush=True)
    write_jsonl(output, [results[t['track_id']] for t in tracks])

if __name__ == '__main__':
    main()

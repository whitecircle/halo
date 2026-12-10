"""Merge accepted metadata only; unknown fields remain null."""
import argparse
import json
from pathlib import Path
from scripts.common import read_jsonl, write_jsonl

def merge(track: dict, mb: dict, ab: dict) -> dict:
    metadata = mb.get('metadata') or {} if mb.get('status') == 'matched' else {}
    if not metadata or not mb.get('mbid') or ab.get('mbid') != mb['mbid']:
        ab = {}
    low = ab.get('low', {}).get('data', {})
    high = ab.get('high', {}).get('data', {}).get('highlevel', {})
    rhythm, tonal = low.get('rhythm', {}), low.get('tonal', {})
    row = {k: None for k in ('mbid', 'duration_ms', 'release_year', 'bpm', 'danceability', 'energy', 'language', 'explicit', 'musical_key', 'matching_confidence')}
    row.update(track_id=track['track_id'], title=track['title'], artist=track['artists'], album=track['album'],
        split=track['split'], genres=[], moods=[], source=['CPCD'], licenses=['CC-BY-4.0'],
        original=track['original'], field_provenance={k: 'CPCD' for k in ('title', 'artist', 'album')}, predicted_attributes={})
    if metadata:
        row.update(mbid=mb['mbid'], duration_ms=metadata.get('length'), matching_confidence=mb['matching_confidence'])
        row['source'].append('MusicBrainz')
        row['licenses'].append('CC0-1.0 (core metadata)')
        row['field_provenance'].update({k: mb['search_url'] for k in ('mbid', 'duration_ms', 'matching_confidence')})

        row['recording_first_release_date'] = metadata.get('first-release-date')
        date = metadata.get('first-release-date', '')
        row['release_year'] = int(date[:4]) if date[:4].isdigit() and len(date) >= 4 else None
        row['field_provenance']['release_year'] = 'MusicBrainz recording first-release-date'
    if low or high:
        row['source'].append('AcousticBrainz')
        row['licenses'].append('CC0-1.0')
        row.update(bpm=rhythm.get('bpm'), danceability=rhythm.get('danceability'), musical_key=tonal.get('key_key'))
        row['musical_scale'] = tonal.get('key_scale')
        row['field_provenance'].update({k: 'AcousticBrainz computed low-level analysis, submission 0' for k in ('bpm', 'danceability', 'musical_key', 'musical_scale')})
        row['predicted_attributes'] = high
        row['field_provenance']['predicted_attributes'] = 'AcousticBrainz high-level classifier output; unverified'
    return row

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['dev', 'train', 'val', 'test'], default='dev')
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--parquet', action='store_true')
    args = parser.parse_args()
    base = args.data_dir or Path('data/processed') / args.split
    def index(name: str) -> dict:
        records = read_jsonl(base / name)
        if any(record.get('split') != args.split for record in records):
            parser.error(f'{name} contains a different split')
        return {r['track_id']: r for r in records}
    mb, ab = index('musicbrainz.jsonl'), index('acousticbrainz.jsonl')
    tracks = read_jsonl(base / 'sample_tracks.jsonl')
    if any(track.get('split') != args.split for track in tracks):
        parser.error('Sample contains a different split')
    rows = [merge(t, mb.get(t['track_id'], {}), ab.get(t['track_id'], {})) for t in tracks]
    write_jsonl(base / 'catalogue.jsonl', rows)
    if args.parquet:
        import pyarrow as pa
        import pyarrow.parquet as pq


        flat = [{k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v for k, v in row.items()} for row in rows]
        pq.write_table(pa.Table.from_pylist(flat), str(base / 'catalogue.parquet'))

if __name__ == '__main__':
    main()

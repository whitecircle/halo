"""Report observed schemas, counts and missing values in all official splits."""
import json
from collections import Counter
from pathlib import Path
from scripts.common import SPLITS, conversations, write_json

def inspect(rows: list[dict]) -> dict:
    tracks = {k: v for d in rows for k, v in d['tracks'].items()}
    turns = [t for d in rows for t in d['turns']]
    return {'conversations': len(rows), 'turns': len(turns), 'unique_tracks': len(tracks),
        'unique_artists': len({a for t in tracks.values() for a in t['track_artists']}),
        'positive': sum(len(t['liked_results']) for t in turns),
        'negative': sum(len(t['disliked_results']) for t in turns),
        'duplicate_conversation_ids': len(rows) - len({d['id'] for d in rows}),
        'duplicate_records': len(rows) - len({json.dumps(d, sort_keys=True) for d in rows}),
        'conversation_schema': {k: type(v).__name__ for k, v in rows[0].items()},
        'turn_schema': {k: type(v).__name__ for k, v in turns[0].items()},
        'track_schema': {k: type(v).__name__ for k, v in next(iter(tracks.values())).items()},
        'track_missing_values': dict(Counter(k for t in tracks.values() for k in next(iter(tracks.values())) if not t.get(k))),
        'turn_missing_values': dict(Counter(k for t in turns for k in turns[0] if not t.get(k)))}

def main() -> None:
    report = {split: inspect(conversations(split)) for split in SPLITS}
    write_json(Path('reports/cpcd_inspection.json'), report)
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()

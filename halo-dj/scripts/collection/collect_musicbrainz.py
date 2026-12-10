"""Conservative recording matching; ambiguous candidates require human review.

Fallback searches only widen retrieval when the strict searches find nothing; the
acceptance rule in matching.py is unchanged by which search found a candidate."""
import argparse
import os
import re
from pathlib import Path
from urllib.parse import urlencode
from scripts.common import Client, JsonlAppender, load_checkpoint, read_jsonl, write_jsonl
from scripts.collection.matching import POLICY_VERSION, decide, fingerprint, rank, selected

BRACKETED = re.compile(r'\s*[\(\[][^\)\]]*[\)\]]')

def quote(value: str) -> str:
    return '"' + value.replace('\\', '\\\\').replace('"', '\\"') + '"'

def url(query: str) -> str:
    return 'https://musicbrainz.org/ws/2/recording/?' + urlencode({'query': query, 'fmt': 'json', 'limit': 25})

def query(title: str, artists: list[str], album: str | None = None) -> str:
    text = 'recording:' + quote(title) + ' AND ' + ' AND '.join('artist:' + quote(artist) for artist in artists)
    return text + (' AND release:' + quote(album) if album else '')

def core_title(title: str) -> str:
    """Title without bracketed annotations such as "(From X)" or "[Karaoke Version]"."""
    return ' '.join(BRACKETED.sub('', title).split())

def searches(track: dict) -> list[str]:
    """Strict searches: full title, every artist, plus a release-constrained search first."""
    artists = track.get('artists', [])
    if not track.get('title') or not artists:
        return []
    queries = [query(track['title'], artists)]
    if track.get('album'):
        queries.insert(0, query(track['title'], artists, track['album']))
    return [url(q) for q in queries]

def fallback_searches(track: dict) -> list[str]:
    """Wider searches, tried in order only while the earlier ones return no recordings."""
    artists = [artist for artist in track.get('artists', []) if artist]
    title = track.get('title') or ''
    if not title or not artists:
        return []
    core = core_title(title)
    queries = []
    if core and core != title:
        queries.append(query(core, artists))
    if len(artists) > 1:
        queries.append(query(title, artists[:1]))
        if core and core != title:
            queries.append(query(core, artists[:1]))
    strict = set(searches(track))
    return [u for u in dict.fromkeys(url(q) for q in queries) if u not in strict]

def recordings_of(response: dict) -> list[dict]:
    return response.get('data', {}).get('recordings', [])

def retrieve(client: Client, track: dict) -> tuple[list[dict], str]:
    responses = [client.get(u) for u in searches(track)]
    if any(r['status'] != 'ok' for r in responses) or any(recordings_of(r) for r in responses):
        return responses, 'strict'
    for fallback in fallback_searches(track):
        response = client.get(fallback)
        responses.append(response)
        if response['status'] != 'ok' or recordings_of(response):
            return responses, 'fallback'
    return responses, 'strict' if len(responses) == len(searches(track)) else 'fallback'

def complete(responses: list[dict]) -> bool:
    return bool(responses) and all(response['status'] == 'ok' and
        isinstance(response.get('data', {}).get('count'), int) and
        response['data']['count'] <= len(recordings_of(response)) for response in responses)

def reusable(previous: dict, track: dict) -> bool:
    return (previous.get('status') != 'error' and previous.get('policy_version') == POLICY_VERSION
            and previous.get('input_fingerprint') == fingerprint(track))

def collect(client: Client, track: dict, split: str) -> dict:
    responses, stage = retrieve(client, track)
    recordings = [recording for response in responses for recording in recordings_of(response)]
    candidates = rank(track, recordings)
    search_complete = complete(responses)
    status = decide(candidates, search_complete)
    if any(response['status'] != 'ok' for response in responses):
        status = 'error'
    choice, equivalents = selected(candidates) if candidates else (None, [])
    row = {'track_id': track['track_id'], 'split': split, 'status': status,
        'mbid': choice['mbid'] if status == 'matched' else None,
        'equivalent_mbids': equivalents if status == 'matched' else [],
        'matching_confidence': choice['confidence'] if choice else None,
        'candidates': candidates, 'search_url': responses[0]['url'] if responses else None,
        'searches': [{k: v for k, v in response.items() if k != 'data'} for response in responses],
        'search_stage': stage, 'search_complete': search_complete,
        'policy_version': POLICY_VERSION, 'input_fingerprint': fingerprint(track),
        'decision_reasons': (choice['review_reasons'] if choice else ['no_candidates']) +
            ([] if search_complete else ['search_incomplete']) +
            (['equivalent_duplicate_recordings'] if equivalents and status == 'matched' else [])}
    if status == 'matched':
        detail = client.get(f"https://musicbrainz.org/ws/2/recording/{row['mbid']}?inc=artists+releases&fmt=json")
        row['metadata_status'] = detail['status']
        row['metadata'] = detail.get('data')
        if detail['status'] != 'ok':
            row['status'] = 'error'
            row['mbid'] = None
            row['equivalent_mbids'] = []
    return row

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['dev', 'train', 'val', 'test'], default='dev')
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--user-agent', default=os.getenv('MUSICBRAINZ_USER_AGENT', 'HALO-DJ-Data/0.1 (https://github.com/suhaimz11/halo-dj)'))
    args = parser.parse_args()
    base = args.data_dir or Path('data/processed') / args.split
    output = base / 'musicbrainz.jsonl'
    tracks = read_jsonl(base / 'sample_tracks.jsonl')
    if any(track.get('split') != args.split for track in tracks):
        parser.error('Sample split differs from --split')
    previous = load_checkpoint(output)
    client = Client('data/raw/musicbrainz/cache', args.user_agent)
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
            print(track['track_id'], row['status'], flush=True)
    # One compaction at the end: sample order, one row per track, stale rows dropped.
    write_jsonl(output, [results[t['track_id']] for t in tracks])

if __name__ == '__main__':
    main()

"""Recording matching based on title, complete artist credit and release evidence."""
import hashlib
import json
import re
from difflib import SequenceMatcher
from scripts.common import normalize

POLICY_VERSION = '3'
MARGIN = .08
DURATION_TOLERANCE_MS = 3000
VERSION_WORDS = re.compile(r'\b(live|demo|remix|karaoke|instrumental|acoustic|remaster(?:ed)?|radio|edit|cover|mono|stereo|re-record(?:ed|ing)?)\b')
# Release-level packaging words. "Version" is deliberately absent: "(Taylor's Version)" is a different recording.
EDITION_WORDS = r'deluxe|expanded|edition|remaster(?:ed)?|anniversary|bonus|special|legacy|reissue|collector'
EDITION_SUFFIX = re.compile(r'\s*(?:[\(\[][^\)\]]*\b(?:' + EDITION_WORDS + r')\b[^\)\]]*[\)\]]|[-–—:]\s*[^-–—:\(\[]*\b(?:' + EDITION_WORDS + r')\b[^-–—:\(\[]*)$')

def fingerprint(track: dict) -> str:
    values = {k: track.get(k) for k in ('track_id', 'title', 'artists', 'album', 'split', 'metadata_conflicts')}
    return hashlib.sha256(json.dumps(values, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, normalize(left), normalize(right)).ratio() if left and right else 0.0

def versions(value: str) -> list[str]:
    return sorted(set(word.replace('remastered', 'remaster') for word in VERSION_WORDS.findall(normalize(value))))

def album_key(value: str) -> str:
    """Album title without trailing edition qualifiers such as "(Deluxe Version)" or "- 2011 Remaster"."""
    value = normalize(value)
    while True:
        stripped = EDITION_SUFFIX.sub('', value).strip()
        if stripped == value or not stripped:
            return value
        value = stripped

def rank(track: dict, recordings: list[dict]) -> list[dict]:
    ranked = []
    expected_artists = sorted(normalize(a) for a in track.get('artists', []) if a)
    unique = {}
    for recording in recordings:
        if not recording.get('id'):
            continue
        if recording['id'] not in unique:
            unique[recording['id']] = dict(recording)
            unique[recording['id']]['releases'] = list(recording.get('releases', []))
        else:
            saved = unique[recording['id']]
            saved['releases'].extend(recording.get('releases', []))
            if recording.get('disambiguation') and not saved.get('disambiguation'):
                saved['disambiguation'] = recording['disambiguation']
    for recording in unique.values():
        credits = [c for c in recording.get('artist-credit', []) if isinstance(c, dict) and 'artist' in c]
        names = [c['artist'].get('name', '') for c in credits]
        credited_names = [c.get('name') or c['artist'].get('name', '') for c in credits]
        artist_sets = [sorted(normalize(a) for a in values if a) for values in (names, credited_names)]
        artist_exact = bool(expected_artists) and expected_artists in artist_sets
        artist_score = max((similarity(' | '.join(expected_artists), ' | '.join(values)) for values in artist_sets), default=0.0)
        title = recording.get('title', '')
        title_exact = bool(track.get('title')) and normalize(track['title']) == normalize(title)
        title_score = similarity(track.get('title') or '', title)
        albums = sorted({r['title'] for r in recording.get('releases', []) if r.get('title')})
        album = track.get('album') or ''
        album_exact = bool(album) and normalize(album) in {normalize(a) for a in albums}
        album_edition_match = bool(album) and not album_exact and album_key(album) in {album_key(a) for a in albums}
        album_score = max((similarity(album, a) for a in albums), default=0.0) if album else None
        if album_edition_match:
            album_score = 1.0
        source_versions = versions(track.get('title') or '')
        target_versions = versions(title + ' ' + (recording.get('disambiguation') or ''))
        reasons = []
        if not title_exact:
            reasons.append('title_not_exact')
        if not artist_exact:
            reasons.append('artist_credit_not_exact')
        if source_versions != target_versions:
            reasons.append('version_conflict')
        if recording.get('video') is True:
            reasons.append('video_recording')
        if album and not (album_exact or album_edition_match):
            reasons.append('album_not_confirmed')
        if track.get('metadata_conflicts'):
            reasons.append('conflicting_source_metadata')
        confidence = (.55 * title_score + .30 * artist_score + .15 * album_score) if album_score is not None else (.6 * title_score + .4 * artist_score)
        ranked.append({'mbid': recording['id'], 'confidence': round(confidence, 5),
            'evidence': {'title_score': title_score, 'artist_score': artist_score, 'album_score': album_score,
                'title_exact': title_exact, 'artist_exact': artist_exact, 'album_exact': album_exact,
                'album_edition_match': album_edition_match,
                'source_versions': source_versions, 'candidate_versions': target_versions},
            'review_reasons': reasons, 'eligible': not reasons, 'recording': recording})
    return sorted(ranked, key=lambda candidate: (-candidate['confidence'], candidate['mbid']))

def equivalent_group(candidates: list[dict]) -> list[dict] | None:
    """Candidates within the margin of the top one that look like duplicate MusicBrainz
    entries for a single recording: all fully eligible, all durations known and within
    DURATION_TOLERANCE_MS. Returned with the most widely released entry first."""
    if not candidates:
        return None
    group = [c for c in candidates if candidates[0]['confidence'] - c['confidence'] < MARGIN]
    if len(group) < 2 or not all(c.get('eligible') for c in group):
        return None
    lengths = [c.get('recording', {}).get('length') for c in group]
    if not all(isinstance(length, int) and length > 0 for length in lengths):
        return None
    if max(lengths) - min(lengths) > DURATION_TOLERANCE_MS:
        return None
    def releases(candidate: dict) -> int:
        return len({r.get('id') or r.get('title') for r in candidate['recording'].get('releases', [])})
    return sorted(group, key=lambda c: (-releases(c), c['mbid']))

def selected(candidates: list[dict]) -> tuple[dict, list[str]]:
    """The candidate to accept when decide() says 'matched', plus equivalent duplicate MBIDs."""
    group = equivalent_group(candidates)
    if group:
        return group[0], [c['mbid'] for c in group[1:]]
    return candidates[0], []

def decide(candidates: list[dict], complete: bool = True) -> str:
    if not candidates:
        return 'unmatched'
    if not complete or not candidates[0].get('eligible', False):
        return 'review'
    if len(candidates) > 1 and candidates[0]['confidence'] - candidates[1]['confidence'] < MARGIN:
        return 'matched' if equivalent_group(candidates) else 'ambiguous'
    return 'matched'

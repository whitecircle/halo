"""Critical invariants, using invented metadata rather than redistributed data."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts.common import Client, normalize, read_jsonl, write_jsonl
from scripts.collection.extract_tracks import extract
from scripts.collection.collect_musicbrainz import decide, rank
from scripts.preprocessing.merge_datasets import merge
from scripts.preprocessing.validate_data import contamination

class PipelineTests(unittest.TestCase):
    def track(self):
        return {'track_ids': 'a', 'track_titles': 'Été', 'track_artists': ['歌手'], 'track_release_titles': None, 'track_canonical_ids': 'a', 'track_cluster_ids': 'cluster'}

    def dialogs(self):
        return [{'id': 'conversation', 'tracks': {'a': self.track()}, 'goal_playlist': ['a'], 'turns': [{'user_query': 'Play summer music', 'liked_results': ['a'], 'disliked_results': [], 'search_results': [['a']]}]}]

    def test_normalization_keeps_unicode_and_versions(self):
        self.assertEqual(normalize('  ÉTÉ  歌手 '), 'été 歌手')
        self.assertNotEqual(normalize('Song live'), normalize('Song'))

    def test_extract_deduplicates_ids_preserves_labels_and_split(self):
        tracks, prefs = extract(self.dialogs() * 2, 'test')
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]['original'], self.track())
        self.assertEqual(prefs[0]['original_turn']['liked_results'], ['a'])
        self.assertEqual(prefs[0]['split'], 'test')
        self.assertEqual(prefs[0]['label_scope'], 'individual_song')

    def test_matching_rejects_ties_and_wrong_artists(self):
        track = extract(self.dialogs(), 'dev')[0][0]
        recording = {'id': 'one', 'title': 'Été', 'artist-credit': [{'artist': {'name': '歌手'}}]}
        self.assertEqual(decide(rank(track, [recording])), 'matched')
        self.assertEqual(decide(rank(track, [recording, dict(recording, id='two')])), 'ambiguous')
        recording['artist-credit'] = [{'artist': {'name': 'Wrong'}}]
        self.assertEqual(decide(rank(track, [recording])), 'review')

    def test_unknowns_and_unaccepted_metadata(self):
        track = extract(self.dialogs(), 'dev')[0][0]
        row = merge(track, {'status': 'ambiguous', 'metadata': {'length': 123}}, {})
        self.assertIsNone(row['duration_ms'])
        self.assertIsNone(row['explicit'])
        self.assertIsNone(row['energy'])
        self.assertEqual(row['title'], 'Été')

    def test_contamination_detects_identical_conversations(self):
        report = contamination(self.dialogs(), self.dialogs())
        self.assertEqual(report['track_cluster_overlap'], 1)
        self.assertEqual(len(report['near_duplicate_conversations']), 1)

    def test_utf8_and_http_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'rows.jsonl'
            write_jsonl(path, [self.track()])
            self.assertEqual(read_jsonl(path), [self.track()])
            import hashlib
            from scripts.common import write_json
            url = 'https://example.invalid/fixture'
            write_json(Path(directory) / (hashlib.sha256(url.encode()).hexdigest() + '.json'), {'status': 'ok', 'data': {}})
            with patch('scripts.common.urlopen', side_effect=AssertionError('cache should avoid HTTP')):
                self.assertEqual(Client(directory, 'test').get(url)['status'], 'ok')

    def test_resume_persists_all_skipped_rows(self):
        from scripts.collection.collect_musicbrainz import main
        previous = [{'track_id': 'a', 'status': 'unmatched'}, {'track_id': 'b', 'status': 'ambiguous'}]
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            write_jsonl(base / 'sample_tracks.jsonl', [{'track_id': 'a', 'split': 'dev'}, {'track_id': 'b', 'split': 'dev'}])
            write_jsonl(base / 'musicbrainz.jsonl', previous)
            with patch('sys.argv', ['collector', '--data-dir', directory]), patch('scripts.collection.collect_musicbrainz.reusable', return_value=True), patch('scripts.common.urlopen', side_effect=AssertionError('no HTTP')):
                main()
            self.assertEqual(read_jsonl(base / 'musicbrainz.jsonl'), previous)

    def test_checkpoint_drops_torn_line_and_keeps_last_row(self):
        from scripts.common import JsonlAppender, load_checkpoint
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'rows.jsonl'
            path.write_bytes(b'{"track_id": "a", "v": 1}\n{"track_id": "a", "v": 2}\n{"track_id": "b", "v"')
            self.assertEqual(load_checkpoint(path), {'a': {'track_id': 'a', 'v': 2}})
            with JsonlAppender(path) as appender:
                appender.write({'track_id': 'b', 'v': 3})
            self.assertEqual(load_checkpoint(path)['b'], {'track_id': 'b', 'v': 3})

    def test_acoustic_resume_follows_accepted_mbid(self):
        from scripts.collection.collect_acousticbrainz import reusable
        track = {'status': 'matched', 'mbid': 'one'}
        self.assertTrue(reusable({'status': 'available', 'mbid': 'one'}, track))
        self.assertFalse(reusable({'status': 'available', 'mbid': 'old'}, track))
        self.assertFalse(reusable({'status': 'error', 'mbid': 'one'}, track))
        self.assertFalse(reusable({'status': 'available', 'mbid': 'one',
            'low': {'status': 'ok'}, 'high': {'status': 'error'}}, track))
        self.assertTrue(reusable({'status': 'no_accepted_mbid', 'mbid': None}, {'status': 'review', 'mbid': None}))

if __name__ == '__main__':
    unittest.main()

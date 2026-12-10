"""Recording ambiguity, sample reproducibility and review invariants."""
import unittest
from scripts.collection.collect_musicbrainz import fallback_searches, reusable, searches
from scripts.collection.extract_tracks import select_sample
from scripts.collection.matching import POLICY_VERSION, album_key, decide, fingerprint, rank, selected
from scripts.collection.review_matches import review_rows, spreadsheet_cell
from scripts.preprocessing.merge_datasets import merge

class MatchingTests(unittest.TestCase):
    def track(self, album='Album'):
        return {'track_id': 'track', 'title': 'Song', 'artists': ['Artist'], 'album': album,
                'split': 'dev', 'original': {}, 'normalized_artists': ['artist']}

    def recording(self, identifier='one', album='Album', **extra):
        return {'id': identifier, 'title': 'Song', 'artist-credit': [{'artist': {'name': 'Artist'}}],
                'releases': [{'title': album}], **extra}

    def test_album_can_separate_otherwise_identical_candidates(self):
        ranked = rank(self.track(), [self.recording(), self.recording('two', 'Other')])
        self.assertEqual(ranked[0]['mbid'], 'one')
        self.assertEqual(decide(ranked), 'matched')

    def test_same_album_remains_ambiguous(self):
        self.assertEqual(decide(rank(self.track(), [self.recording(), self.recording('two')])), 'ambiguous')

    def test_duplicate_search_hits_keep_album_evidence(self):
        first = self.recording()
        second = self.recording(album='Other')
        ranked = rank(self.track(), [first, second])
        self.assertEqual(len(ranked), 1)
        self.assertEqual(decide(ranked), 'matched')
        self.assertEqual(len(first['releases']), 1)

    def test_versions_missing_album_and_partial_search_require_review(self):
        for recording in (self.recording(disambiguation='demo'), self.recording(album='Other'), self.recording(video=True)):
            self.assertEqual(decide(rank(self.track(), [recording])), 'review')
        self.assertEqual(decide(rank(self.track(), [self.recording()]), complete=False), 'review')

    def test_missing_and_additional_artists_are_not_accepted(self):
        recording = self.recording()
        recording['artist-credit'].append({'artist': {'name': 'Guest'}})
        self.assertEqual(decide(rank(self.track(), [recording])), 'review')

    def test_sample_is_reproducible_without_relying_on_input_order(self):
        tracks = [{'track_id': str(index)} for index in range(100)]
        first = select_sample(tracks, 20, 'random', 42)
        self.assertEqual(first, select_sample(list(reversed(tracks)), 20, 'random', 42))
        self.assertNotEqual(first, select_sample(tracks, 20, 'random', 43))
        self.assertEqual(len({row['track_id'] for row in first}), 20)
        with self.assertRaises(ValueError):
            select_sample(tracks, 0, 'random', 42)

    def test_resume_requires_same_policy_and_input(self):
        track = self.track()
        previous = {'status': 'matched', 'policy_version': POLICY_VERSION, 'input_fingerprint': fingerprint(track)}
        self.assertTrue(reusable(previous, track))
        self.assertFalse(reusable(previous, self.track('Different album')))
        self.assertFalse(reusable({'status': 'matched'}, track))

    def test_review_preserves_prior_selection_and_leaves_decision_blank(self):
        match = {'track_id': 'track', 'status': 'matched', 'mbid': 'one',
                 'candidates': [{'recording': self.recording()}]}
        rows, summary = review_rows([self.track()], [match])
        self.assertTrue(rows[0]['previously_selected'])
        self.assertEqual(rows[0]['decision'], '')
        self.assertEqual(summary[0]['policy_suggestion'], 'review')
        self.assertEqual(match['status'], 'matched')
        self.assertEqual(spreadsheet_cell('=formula'), "'=formula")

    def test_search_uses_all_artists_and_optional_release(self):
        track = self.track()
        track['artists'].append('Guest')
        from urllib.parse import parse_qs, urlparse
        queries = [parse_qs(urlparse(url).query)['query'][0] for url in searches(track)]
        self.assertIn('release:"Album"', queries[0])
        self.assertTrue(all('artist:"Guest"' in query for query in queries))

    def test_album_editions_confirm_release_but_versions_do_not(self):
        for variant in ('Album (Deluxe Version )', 'Album [Expanded Edition]', 'Album - 2011 Remaster', 'Album (20th Anniversary Edition)'):
            ranked = rank(self.track(), [self.recording(album=variant)])
            self.assertEqual(decide(ranked), 'matched', variant)
            self.assertTrue(ranked[0]['evidence']['album_edition_match'])
        for different in ("Album (Taylor's Version)", 'Album II', 'Album Live'):
            self.assertEqual(decide(rank(self.track(), [self.recording(album=different)])), 'review', different)
        self.assertEqual(album_key('Deluxe Edition'), 'deluxe edition')

    def test_duplicate_entries_with_same_duration_are_one_recording(self):
        first = self.recording('one', length=200000, releases=[{'id': 'r1', 'title': 'Album'}, {'id': 'r2', 'title': 'Album'}])
        second = self.recording('two', length=201500)
        ranked = rank(self.track(), [second, first])
        self.assertEqual(decide(ranked), 'matched')
        choice, equivalents = selected(ranked)
        self.assertEqual((choice['mbid'], equivalents), ('one', ['two']))
        far = self.recording('two', length=240000)
        self.assertEqual(decide(rank(self.track(), [first, far])), 'ambiguous')
        unknown = self.recording('two')
        self.assertEqual(decide(rank(self.track(), [first, unknown])), 'ambiguous')
        # An ineligible near-tie (here a live version) still blocks acceptance, as before.
        live = self.recording('two', length=200000, disambiguation='live')
        self.assertEqual(decide(rank(self.track(), [first, live])), 'ambiguous')

    def test_fallback_searches_widen_retrieval_only(self):
        track = dict(self.track(), title='Song (From The Musical) [Karaoke Version]', artists=['Artist', 'Guest'])
        from urllib.parse import parse_qs, urlparse
        queries = [parse_qs(urlparse(url).query)['query'][0] for url in fallback_searches(track)]
        self.assertEqual(queries[0], 'recording:"Song" AND artist:"Artist" AND artist:"Guest"')
        self.assertIn('recording:"Song (From The Musical) [Karaoke Version]" AND artist:"Artist"', queries)
        self.assertIn('recording:"Song" AND artist:"Artist"', queries)
        self.assertFalse(set(fallback_searches(track)) & set(searches(track)))
        self.assertEqual(fallback_searches(self.track()), [])
        recording = dict(self.recording(), title='Song')
        self.assertEqual(decide(rank(track, [recording])), 'review')

    def test_acoustic_data_requires_same_accepted_mbid(self):
        mb = {'status': 'matched', 'mbid': 'one', 'matching_confidence': 1,
              'search_url': 'https://example.invalid', 'metadata': {'length': 1000}}
        ab = {'mbid': 'different', 'low': {'data': {'rhythm': {'bpm': 120}}}}
        self.assertIsNone(merge(self.track(), mb, ab)['bpm'])

if __name__ == '__main__':
    unittest.main()

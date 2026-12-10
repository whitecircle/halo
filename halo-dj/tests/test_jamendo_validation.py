"""Regression checks for the validation gates using invented catalogue entries."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from scripts.generation.build_dataset import fmt_song
from scripts.preprocessing.prepare_jamendo import verify_report
from scripts.preprocessing.validate_jamendo import artist_metadata, audit_rows, playlist, sha256, split_audit, stats


class JamendoValidationTests(unittest.TestCase):
    def example(self):
        catalogue = {str(i): {'track_id': str(i), 'title': f'Song {i}', 'artist': f'Artist {i}',
                              'moods': ['relaxing'], 'genres': [], 'dup_group': None} for i in range(30)}
        prompt = [{'role': 'system', 'content': 'Choose songs'}, {'role': 'user', 'content':
            'Calm, 6 songs.\n\nCandidate songs:\n' + '\n'.join(fmt_song(s) for s in catalogue.values())}]
        answer = lambda count: json.dumps({'playlist': [{'id': str(i), 'title': f'Song {i}', 'artist': f'Artist {i}'} for i in range(count)]})
        chosen = [{'role': 'assistant', 'content': answer(6)}]
        dpo = {'prompt': prompt, 'chosen': chosen, 'rejected': [{'role': 'assistant', 'content': answer(5)}]}
        ev = {'prompt': prompt, 'candidate_ids': list(catalogue), 'candidates': catalogue,
              'gold_ids': [str(i) for i in range(6)], 'n': 6, 'group': 'calm', 'want_genre': None,
              'avoid_genre': None, 'avoid_tags': []}
        return {'prompt': prompt + chosen}, dpo, ev, catalogue

    def test_valid_pair_and_invalid_rejected_gate(self):
        sft, dpo, ev, catalogue = self.example()
        self.assertEqual(audit_rows([sft], [dpo], [ev], catalogue)['errors'], [])
        dpo['rejected'] = copy.deepcopy(dpo['chosen'])
        self.assertIn('identical', audit_rows([sft], [dpo], [ev], catalogue)['errors'][0]['error'])

    def test_rejects_bad_roles_stale_metadata_and_wrong_titles(self):
        for mutation in ('role', 'stale', 'title'):
            sft, dpo, ev, catalogue = self.example()
            if mutation == 'role':
                dpo['rejected'][0]['role'] = 'user'
            elif mutation == 'stale':
                ev['prompt'] = [{'role': 'user', 'content': 'Other prompt'}]
            else:
                bad = json.loads(dpo['rejected'][0]['content'])
                bad['playlist'][0]['title'] = 'Wrong song title'
                dpo['rejected'][0]['content'] = json.dumps(bad)
            self.assertTrue(audit_rows([sft], [dpo], [ev], catalogue)['errors'], mutation)

    def test_rejects_count_mismatch_and_malformed_playlist(self):
        sft, dpo, ev, catalogue = self.example()
        self.assertTrue(audit_rows([sft], [], [ev], catalogue)['errors'])
        for text in ('[]', '{"playlist": []}', '{"playlist": [{"id": "1"}]}'):
            with self.assertRaises(ValueError):
                playlist(text)

    def test_artist_case_overlap_and_distinct_punctuation_names(self):
        _, _, ev, catalogue = self.example()
        other = copy.deepcopy(ev)
        other['candidate_ids'] = ['other']
        catalogue['0']['artist'] = 'RoeAudionews'
        catalogue['other'] = dict(catalogue['0'], track_id='other', artist='roeaudionews')
        identities = {i: {'ARTIST_ID': i} for i in catalogue}
        identities['other'] = identities['0']
        result = split_audit({'train': [ev], 'val': [], 'test': [other]}, catalogue, identities)
        pair = result['cross_split']['train_vs_test']
        self.assertEqual(pair['artists'], [])
        self.assertEqual(pair['artist_keys'], ['roeaudionews'])
        self.assertEqual(pair['artist_ids'], ['0'])

    def test_tsv_literal_quotes_and_token_limit_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'raw.meta.tsv'
            path.write_text('TRACK_ID\tARTIST_ID\tTRACK_NAME\n1\ta\t"Unclosed\n2\tb\tSong\n', encoding='utf-8')
            self.assertEqual(set(artist_metadata(path)), {'1', '2'})
        self.assertEqual(stats([4095, 4096, 4097], 4096)['over_limit_rows'], [3])

    def test_export_refuses_changed_inputs_and_incomplete_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'source.jsonl'
            path.write_text('original', encoding='utf-8')
            report = {'original_inputs_unchanged': True, 'structure': {'train': {'errors': []}},
                      'input_sha256': {str(path): sha256(path)}, 'token_lengths': {'splits': {}},
                      'semantic': {'cross_split': {}}, 'sources': {'artist_metadata': 'metadata'},
                      'train_selection': {'excluded_union_rows': [1], 'artist_overlap_rows': [1], 'semantic_overlap_rows': []}}
            verify_report(report)
            report['train_selection']['excluded_union_rows'] = []
            with self.assertRaisesRegex(ValueError, 'every artist'):
                verify_report(report)
            path.write_text('changed', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Input changed'):
                verify_report(report)


if __name__ == '__main__':
    unittest.main()

"""Reproductions of the validation failures found in PR #5."""
import copy
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.eval import score_row
from scripts.common import write_jsonl
from scripts.generation.build_dataset import artist_identity, artist_key, fmt_song, load_catalogue, violations
from scripts.preprocessing.validate_dataset import check_dpo, dpo_lengths, lengths, main


class Tokenizer:
    def apply_chat_template(self, prompt, tokenize=True, **kwargs):
        text = '\n'.join(m['content'] for m in prompt)
        return self(text) if tokenize else text

    def __call__(self, text, **kwargs):
        n = 5000 if text == 'long' else len(text.split())
        return {'input_ids': list(range(n)), 'attention_mask': [1] * n}


class DatasetRegressionTests(unittest.TestCase):
    def files(self, root):
        catalogue = []
        for split_index, split in enumerate(('train', 'val', 'test')):
            songs = [{'track_id': f'track_{split_index * 30 + i:07d}', 'title': f'Song {i}',
                      'artist': f'Artist {split_index}-{i}', 'moods': ['relaxing'], 'genres': [],
                      'dup_group': None} for i in range(30)]
            catalogue += songs
            prompt = [{'role': 'system', 'content': 'Choose music'}, {'role': 'user', 'content':
                f'{split} request, 6 songs.\n\nCandidate songs:\n' + '\n'.join(fmt_song(s) for s in songs)}]
            answer = lambda count: json.dumps({'playlist': [{'id': s['track_id'], 'title': s['title'], 'artist': s['artist']}
                                                           for s in songs[:count]]})
            chosen = [{'role': 'assistant', 'content': answer(6)}]
            dpo = {'prompt': prompt, 'chosen': chosen, 'rejected': [{'role': 'assistant', 'content': answer(5)}]}
            ev = {'prompt': prompt, 'candidate_ids': [s['track_id'] for s in songs],
                  'candidates': {s['track_id']: s for s in songs}, 'gold_ids': [s['track_id'] for s in songs[:6]],
                  'n': 6, 'group': 'calm', 'want_genre': None, 'avoid_genre': None, 'avoid_tags': []}
            for kind, row in (('sft', {'prompt': prompt + chosen}), ('dpo', dpo), ('eval', ev)):
                write_jsonl(root / f'{kind}_{split}.jsonl', [row])
        write_jsonl(root / 'catalogue.jsonl', catalogue)

    def run_validator(self, root, extra=()):
        args = ['validate', '--data', str(root), '--eval-dir', str(root), '--train-eval', str(root / 'eval_train.jsonl'),
                '--catalogue', str(root / 'catalogue.jsonl'), '--tokenizer', 'fake-local', '--out', str(root / 'report.md'), *extra]
        fake_transformers = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda _: Tokenizer()))
        with patch('sys.argv', args), patch.dict('sys.modules', {'transformers': fake_transformers}), \
             patch('scripts.preprocessing.validate_dataset.check_near_duplicates', return_value={}), patch('builtins.print'):
            with self.assertRaises(SystemExit) as result:
                main()
        return result.exception.code, json.loads((root / 'report.json').read_text(encoding='utf-8'))

    def test_valid_complete_files_pass_and_are_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.files(root)
            before = {p: p.read_bytes() for p in root.glob('*.jsonl')}
            status, report = self.run_validator(root)
            self.assertEqual(status, 0, report['blockers'])
            self.assertEqual(set(report['dpo_pairs']), {'train', 'val', 'test'})
            self.assertTrue(all(p.read_bytes() == data for p, data in before.items()))

    def test_missing_dpo_file_in_any_split_blocks(self):
        for split in ('train', 'val', 'test'):
            with self.subTest(split=split), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.files(root)
                (root / f'dpo_{split}.jsonl').unlink()
                status, report = self.run_validator(root)
                self.assertEqual(status, 1)
                self.assertTrue(any(f'{split}: dpo' in b for b in report['blockers']))

    def test_truncated_dpo_and_identical_train_responses_block(self):
        for mutation in ('truncated', 'identical', 'misaligned'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.files(root)
                path = root / 'dpo_train.jsonl'
                pair = json.loads(path.read_text(encoding='utf-8'))
                if mutation == 'identical':
                    pair['rejected'] = copy.deepcopy(pair['chosen'])
                elif mutation == 'misaligned':
                    pair['prompt'][1]['content'] = 'Different prompt'
                write_jsonl(path, [] if mutation == 'truncated' else [pair])
                status, report = self.run_validator(root)
                self.assertEqual(status, 1, report)

    def test_length_checks_cover_mapping_return_and_both_dpo_sides(self):
        tok = Tokenizer()
        prompt = [{'role': 'assistant', 'content': 'long'}]
        self.assertEqual(len(tok.apply_chat_template(prompt)), 2)  # Original bug counted mapping keys.
        self.assertEqual(lengths([{'prompt': prompt}], tok)['max'], 5000)
        pair = {'prompt': [], 'chosen': [{'role': 'assistant', 'content': 'short'}], 'rejected': prompt}
        result = dpo_lengths([pair], tok)
        self.assertEqual(result['chosen']['max'], 1)
        self.assertEqual(result['rejected']['max'], 5000)

    def test_over_limit_sequences_and_tokenizer_failure_block(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.files(root)
            status, report = self.run_validator(root, ['--max_len', '1'])
            self.assertEqual(status, 1)
            self.assertTrue(any('/rejected:' in b for b in report['blockers']))
            failing = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda _: (_ for _ in ()).throw(OSError('offline'))))
            args = ['validate', '--data', str(root), '--eval-dir', str(root), '--train-eval', str(root / 'eval_train.jsonl'),
                    '--catalogue', str(root / 'catalogue.jsonl'), '--tokenizer', 'unavailable', '--out', str(root / 'report.md')]
            with patch('sys.argv', args), patch.dict('sys.modules', {'transformers': failing}), \
                 patch('scripts.preprocessing.validate_dataset.check_near_duplicates', return_value={}), patch('builtins.print'):
                with self.assertRaises(SystemExit) as result:
                    main()
            self.assertEqual(result.exception.code, 1)

    def test_dpo_count_mismatch_cannot_pass_zip(self):
        self.assertTrue(check_dpo([{}], [], {})['errors'])

    def test_artist_identity_is_consistent_for_raw_and_old_metadata(self):
        self.assertNotEqual(artist_key('DK'), artist_key('[dK]'))
        songs = [{'track_id': str(i), 'artist': name, 'artist_key': 'stale-key', 'moods': ['relaxing'], 'genres': []}
                 for i, name in enumerate(('RoeAudionews', 'RoeAudionews', 'roeaudionews'))]
        row = {'candidates': {s['track_id']: s for s in songs}, 'n': 3, 'group': 'calm', 'avoid_genre': None,
               'want_genre': None, 'avoid_tags': [], 'gold_ids': [s['track_id'] for s in songs]}
        self.assertIn('artist_limit', violations(songs, songs, row))
        self.assertEqual(score_row(row, row['gold_ids'])['artist_rule_ok'], 0)
        for s in songs:
            s['artist_id'] = 'same-source-id'
            s['artist'] = f'Alias {s["track_id"]}'
        self.assertIn('artist_limit', violations(songs, songs, row))
        self.assertEqual(score_row(row, row['gold_ids'])['artist_rule_ok'], 0)

    def test_catalogue_uses_stable_ids_without_modifying_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'catalogue.jsonl'
            write_jsonl(source, [{'track_id': 'a', 'title': 'A', 'artist': 'DK'},
                                 {'track_id': 'b', 'title': 'B', 'artist': '[dK]'}])
            raw = root / 'raw.meta.tsv'
            raw.write_text('TRACK_ID\tARTIST_ID\na\tartist_432148\nb\tartist_004227\n', encoding='utf-8')
            before = source.read_bytes()
            songs = load_catalogue(source, raw)
            self.assertNotEqual(artist_identity(songs[0]), artist_identity(songs[1]))
            self.assertEqual(source.read_bytes(), before)


    def test_validator_scores_evaluation_candidates_by_catalogue_artist_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.files(root)
            tracks = [json.loads(line)['track_id'] for line in (root / 'catalogue.jsonl').read_text(encoding='utf-8').splitlines()]
            # The first three chosen train songs have different display names but one source artist.
            ids = {t: ('artist_shared' if i < 3 else f'artist_{i:06d}') for i, t in enumerate(tracks)}
            (root / 'raw.meta.tsv').write_text('TRACK_ID\tARTIST_ID\n' + ''.join(f'{t}\t{a}\n' for t, a in ids.items()),
                                               encoding='utf-8')
            status, report = self.run_validator(root, ['--artist-metadata', str(root / 'raw.meta.tsv')])
            self.assertEqual(status, 1)
            self.assertIn('Chosen violates a rule or mood constraint',
                          [e['error'] for e in report['structure']['train']['errors']])
            self.assertFalse(report['structure']['val']['errors'])

    def test_builder_requires_artist_metadata(self):
        from scripts.generation import build_dataset
        with patch('sys.argv', ['build_dataset', '--catalogue', 'missing.jsonl']), patch('sys.stderr'):
            with self.assertRaises(SystemExit) as result:
                build_dataset.main()
        self.assertEqual(result.exception.code, 2)

    def test_catalogue_track_missing_from_artist_metadata_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_jsonl(root / 'catalogue.jsonl', [{'track_id': 'a', 'title': 'A', 'artist': 'DK'}])
            (root / 'raw.meta.tsv').write_text('TRACK_ID\tARTIST_ID\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'a has no artist ID'):
                load_catalogue(root / 'catalogue.jsonl', root / 'raw.meta.tsv')


if __name__ == '__main__':
    unittest.main()

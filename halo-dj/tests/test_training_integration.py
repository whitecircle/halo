"""CPU-only checks for scoring and training-data boundaries."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from evaluation.generate_dj import prompt_messages
from evaluation.score_seeds import main as score_seeds
from scripts.generation.build_offline_grpo import rescore, reward, validate_training_rows

class IntegrationTests(unittest.TestCase):
    def row(self):
        return {'prompt': [{'role': 'user', 'content': 'Calm music'}],
                'avoid_tags': [], 'avoid_genre': None, 'want_genre': None,
                'group': 'calm', 'n': 1, 'gold_ids': ['one'],
                'candidates': {'one': {'artist': 'Example', 'moods': ['relaxing'], 'genres': []}}}

    def test_reward_gold_and_invalid(self):
        self.assertEqual(reward(self.row(), '{"playlist":[{"id":"one"}]}'), 1.0)
        self.assertEqual(reward(self.row(), 'invalid'), -1.0)

    def genre_row(self):
        row = self.row()
        row.update(want_genre='jazz', n=2, gold_ids=['one', 'two'])
        row['candidates'] = {'one': {'artist': 'A', 'moods': ['relaxing'], 'genres': ['jazz']},
                             'two': {'artist': 'B', 'moods': ['relaxing'], 'genres': ['rock']}}
        return row

    def test_genre_reward(self):
        row, out = self.genre_row(), '{"playlist":[{"id":"one"},{"id":"two"}]}'
        base = reward(row, out)
        self.assertEqual(reward(row, out, 0.0), base)
        self.assertAlmostEqual(reward(row, out, 0.2), round(0.8 * base + 0.2 * 0.5, 4))
        self.assertEqual(reward(self.row(), '{"playlist":[{"id":"one"}]}', 0.5), 1.0)  # no preferred genre
        self.assertEqual(reward(row, 'invalid', 0.2), -1.0)

    def test_rescore(self):
        row = self.genre_row()
        good, half = '{"playlist":[{"id":"one"},{"id":"one"}]}', '{"playlist":[{"id":"one"},{"id":"two"}]}'
        group = {'prompt': row['prompt'], 'completions': [[{'role': 'assistant', 'content': c}] for c in (good, half)],
                 'rewards': [0, 0]}
        with tempfile.TemporaryDirectory() as directory:
            src, out = Path(directory) / 'g.jsonl', Path(directory) / 'o.jsonl'
            src.write_text(json.dumps(group) + '\n', encoding='utf-8')
            kept, dropped, rews = rescore([row], src, out, 0.2)
            self.assertEqual((kept, dropped), (1, 0))
            self.assertEqual(json.loads(out.read_text())['rewards'], [reward(row, good, 0.2), reward(row, half, 0.2)])

    def test_prompt_excludes_gold_assistant(self):
        row = self.row()
        messages = row['prompt'] + [{'role': 'assistant', 'content': 'gold'}]
        self.assertEqual(prompt_messages({'prompt': messages}, 'prompt'), row['prompt'])
        self.assertEqual(len(messages), 2)

    def test_training_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'train.jsonl'
            path.write_text(json.dumps({'prompt': self.row()['prompt']}) + '\n', encoding='utf-8')
            validate_training_rows([self.row()], path)
            heldout = self.row()
            heldout['prompt'] = [{'role': 'user', 'content': 'Held out request'}]
            with self.assertRaisesRegex(ValueError, 'outside'):
                validate_training_rows([heldout], path)
            stale = self.row()
            del stale['avoid_tags']
            with self.assertRaisesRegex(ValueError, 'stale'):
                validate_training_rows([stale], path)

    def test_multiseed_aggregation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, prediction, output = root / 'data.jsonl', root / 'pred.jsonl', root / 'nested/result.json'
            data.write_text(json.dumps(self.row()) + '\n', encoding='utf-8')
            prediction.write_text(json.dumps({'output': '{"playlist":[{"id":"one"}]}'}) + '\n', encoding='utf-8')
            with patch('sys.argv', ['score', '--data', str(data), '--out', str(output), str(prediction), str(prediction)]), patch('builtins.print'):
                score_seeds()
            result = json.loads(output.read_text(encoding='utf-8'))
            self.assertEqual(result['aggregate']['constraints']['constraints_ok'], {'mean': 100.0, 'std': 0.0})

if __name__ == '__main__':
    unittest.main()

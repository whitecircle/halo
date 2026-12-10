"""Audit preserved Jamendo SFT/DPO files without loading an LLM or the stale train evaluation file.

Optional tokenizer and sentence encoder are inference-only and loaded from local paths.
All row references in reports are one-based. Run from the repository root.
"""
import argparse
import ast
import collections
import hashlib
import importlib.metadata
import importlib.util
import itertools
import json
import math
import platform
import re
import subprocess
import tomllib
import unicodedata
from pathlib import Path

from evaluation.eval import CONSTRAINTS, score_row
from scripts.common import read_jsonl, write_json, write_jsonl
from scripts.generation.build_dataset import fmt_song

SPLITS = ('train', 'val', 'test')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_report(path, report):
    # Keep report byte hashes stable when Git checks out the evidence on Linux or Windows.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8', newline='\n')


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def request(row):
    return row['prompt'][1]['content'].split('\n\nCandidate songs:\n', 1)[0]


def messages(value, roles):
    if not isinstance(value, list) or len(value) != len(roles):
        raise ValueError(f'Expected message roles {roles}')
    for msg, role in zip(value, roles):
        if not isinstance(msg, dict) or msg.get('role') != role or not isinstance(msg.get('content'), str) or not msg['content'].strip():
            raise ValueError(f'Invalid {role} message')


def playlist(text):
    obj = json.loads(text)
    if not isinstance(obj, dict) or set(obj) != {'playlist'} or not isinstance(obj['playlist'], list) or not obj['playlist']:
        raise ValueError('Expected a nonempty playlist object')
    for song in obj['playlist']:
        if not isinstance(song, dict) or set(song) != {'id', 'title', 'artist'} or not all(isinstance(v, str) and v for v in song.values()):
            raise ValueError('Invalid playlist item')
    return obj['playlist']


def audit_rows(sft, dpo, evaluations, catalogue):
    errors, rejected_counts = [], collections.Counter()
    if not sft:
        errors.append({'row': None, 'error': 'Dataset is empty'})
    if len(sft) != len(dpo) or len(sft) != len(evaluations):
        errors.append({'row': None, 'error': 'SFT, DPO and evaluation row counts differ'})
    for index, (s, d, ev) in enumerate(zip(sft, dpo, evaluations), 1):
        try:
            messages(s.get('prompt'), ['system', 'user', 'assistant'])
            messages(d.get('prompt'), ['system', 'user'])
            messages(d.get('chosen'), ['assistant'])
            messages(d.get('rejected'), ['assistant'])
            if s['prompt'] != d['prompt'] + d['chosen'] or ev['prompt'] != d['prompt']:
                raise ValueError('SFT/DPO/evaluation prompt or chosen mismatch')
            ids = ev['candidate_ids']
            if len(ids) != 30 or len(set(ids)) != 30 or set(ev['candidates']) != set(ids):
                raise ValueError('Expected exactly 30 unique candidates')
            songs = [catalogue[i] for i in ids]
            if len({s.get('dup_group') or s['track_id'] for s in songs}) != 30:
                raise ValueError('Duplicate recording group in candidates')
            text = d['prompt'][1]['content'].split('\n\nCandidate songs:\n', 1)[1]
            if text != '\n'.join(fmt_song(song) for song in songs):
                raise ValueError('Candidate text differs from catalogue')
            for song in songs:
                if any(ev['candidates'][song['track_id']].get(k) != song.get(k) for k in ('artist', 'moods', 'genres', 'dup_group')):
                    raise ValueError('Evaluation candidate metadata differs from catalogue')
            chosen, rejected = (playlist(d[k][0]['content']) for k in ('chosen', 'rejected'))
            chosen_ids = [s['id'] for s in chosen]
            if chosen_ids != ev['gold_ids']:
                raise ValueError('Chosen IDs differ from evaluation gold')
            for song in chosen + rejected:
                if song['id'] in catalogue and any(song[k] != catalogue[song['id']][k] for k in ('title', 'artist')):
                    raise ValueError('Response title/artist differs from catalogue')
            scores = score_row(ev, chosen_ids)
            if scores['constraints_ok'] != 1 or scores['mood_precision'] != 1:
                raise ValueError('Chosen violates a rule or mood constraint')
            rejected_ids = [s['id'] for s in rejected]
            if chosen_ids == rejected_ids:
                raise ValueError('Chosen and rejected playlists are identical')
            scores = score_row(ev, rejected_ids)
            broken = [k for k in CONSTRAINTS if scores[k] != 1]
            if scores['mood_precision'] != 1:
                broken.append('mood_precision')
            if not broken:
                raise ValueError('Rejected breaks no checked rule')
            rejected_counts.update(broken)
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            errors.append({'row': index, 'error': str(exc)})
    return {'sft_rows': len(sft), 'dpo_rows': len(dpo), 'evaluation_rows': len(evaluations),
            'errors': errors, 'rejected_rule_failures': dict(rejected_counts)}


def artist_metadata(path):
    # MTG's TSV contains literal quotes; csv's quote interpretation loses rows.
    lines = path.read_text(encoding='utf-8').splitlines()
    header = lines[0].split('\t')
    return {p[0]: dict(zip(header, p)) for line in lines[1:] if len(p := line.split('\t')) >= len(header)}


def split_audit(rows, catalogue, identities=None):
    indexes, within = {}, {}
    for split, examples in rows.items():
        ids = {i for row in examples for i in row['candidate_ids']}
        artists = {catalogue[i]['artist'] for i in ids}
        counts = collections.Counter(normalized(request(row)) for row in examples)
        indexes[split] = {'tracks': ids, 'artists': artists, 'artist_keys': {normalized(a) for a in artists},
                          'punctuation_folded_artists': {re.sub(r'[^\w]+', '', normalized(a)) for a in artists},
                          'recording_groups': {catalogue[i].get('dup_group') or i for i in ids}, 'requests': set(counts)}
        if identities is not None:
            indexes[split]['artist_ids'] = {identities[i]['ARTIST_ID'] for i in ids}
        within[split] = {'unique_requests': len(counts), 'repeated_request_groups': sum(v > 1 for v in counts.values()),
                         'extra_repeated_rows': sum(v - 1 for v in counts.values())}
    pairs = {}
    for left, right in itertools.combinations(SPLITS, 2):
        pairs[f'{left}_vs_{right}'] = {key: sorted(indexes[left][key] & indexes[right][key]) for key in indexes[left]}
    return {'within_split': within, 'cross_split': pairs}


def stats(values, limit):
    ordered = sorted(values)
    return {'count': len(values), 'min': min(values), 'mean': round(sum(values) / len(values), 2),
            **{f'p{q}': ordered[math.ceil(q / 100 * len(values)) - 1] for q in (50, 95, 99)},
            'max': max(values), 'over_limit_rows': [i for i, n in enumerate(values, 1) if n > limit]}


def token_audit(sft, dpo, tokenizer_path, limit):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    result = {'limit': limit, 'model': 'Qwen/Qwen3-4B-Instruct-2507',
              'revision': (Path(tokenizer_path) / 'revision.txt').read_text().strip(),
              'files': {p.name: sha256(p) for p in sorted(Path(tokenizer_path).glob('*.json'))}, 'splits': {}}
    for split in SPLITS:
        lengths = collections.defaultdict(list)
        for s, d in zip(sft[split], dpo[split]):
            prompt = tok.apply_chat_template(d['prompt'], tokenize=False, add_generation_prompt=True)
            prompt_ids = tok(prompt, add_special_tokens=False)['input_ids']
            lengths['prompt'].append(len(prompt_ids))
            for side in ('chosen', 'rejected'):
                full = tok.apply_chat_template(d['prompt'] + d[side], tokenize=False, add_generation_prompt=False)
                if not full.startswith(prompt):
                    raise ValueError('Chat template is not prefix preserving')
                n = len(tok(full, add_special_tokens=False)['input_ids'])
                lengths[f'dpo_{side}'].append(n)
                lengths[f'{side}_completion'].append(n - len(prompt_ids))
            full = tok.apply_chat_template(s['prompt'], tokenize=False, add_generation_prompt=False)
            lengths['sft'].append(len(tok(full, add_special_tokens=False)['input_ids']))
        result['splits'][split] = {key: stats(v, limit) for key, v in lengths.items()}
    result['assistant_prefix'] = '<|im_start|>assistant\n'
    result['assistant_prefix_token_ids'] = tok.encode(result['assistant_prefix'], add_special_tokens=False)
    return result


def semantic_audit(rows, model_path, threshold, output):
    import numpy as np
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(model_path), device='cpu', local_files_only=True)
    model.max_seq_length = 256
    texts = {split: [request(row) for row in examples] for split, examples in rows.items()}
    request_token_lengths = {split: [len(v) for v in model.tokenizer(values, truncation=False)['input_ids']]
                             for split, values in texts.items()}
    if any(n > model.max_seq_length for values in request_token_lengths.values() for n in values):
        raise ValueError('Sentence encoder would truncate a request')
    vectors = {split: model.encode(values, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
               for split, values in texts.items()}
    result = {'model': 'sentence-transformers/all-MiniLM-L6-v2', 'snapshot': Path(model_path).name,
              'threshold': threshold, 'device': 'cpu', 'max_seq_length': 256,
              'request_max_tokens': {s: max(v) for s, v in request_token_lengths.items()},
              'files': {str(p.relative_to(model_path)).replace('\\', '/'): sha256(p)
                        for p in sorted(Path(model_path).rglob('*')) if p.is_file() and p.suffix in ('.json', '.safetensors', '.txt')},
              'method': 'Cosine similarity of request text only; candidates and answers excluded. High scores are review flags, not proof of leakage.',
              'cross_split': {}}
    review, train_exclude = [], set()
    for left, right in itertools.combinations(SPLITS, 2):
        sim = vectors[left] @ vectors[right].T
        ii, jj = np.where(sim >= threshold)
        pairs = sorted(((int(i), int(j), float(sim[i, j])) for i, j in zip(ii, jj)), key=lambda p: (-p[2], p[0], p[1]))
        key = f'{left}_vs_{right}'
        result['cross_split'][key] = {'pairs_at_0_90': int((sim >= .9).sum()), 'pairs_at_threshold': len(pairs),
                                     'pairs_at_0_98': int((sim >= .98).sum()),
                                     'left_rows_flagged': len(set(int(i) for i in ii)),
                                     'right_rows_flagged': len(set(int(j) for j in jj)),
                                     'top_pairs': [{'left_row': i + 1, 'right_row': j + 1, 'cosine': round(v, 6)} for i, j, v in pairs[:20]]}
        for i, j, v in pairs:
            review.append({'pair': key, 'left_row': i + 1, 'right_row': j + 1, 'cosine': round(v, 6),
                           'left_request': texts[left][i], 'right_request': texts[right][j]})
            if left == 'train':
                train_exclude.add(i)
    write_jsonl(output, review)
    return result, train_exclude


def prepare(rows, sft, dpo, excluded, output):
    """Export new local HF DatasetDicts; Halo calls development validation 'test'."""
    from datasets import Dataset, DatasetDict, load_from_disk
    if output.exists():
        raise ValueError(f'Refusing to overwrite prepared output: {output}')
    counts = {}
    for kind, sources in (('sft', sft), ('dpo', dpo)):
        train = [row for i, row in enumerate(sources['train']) if i not in excluded]
        ds = DatasetDict({'train': Dataset.from_list(train), 'test': Dataset.from_list(sources['val'])})
        ds.save_to_disk(str(output / kind))
        loaded = load_from_disk(str(output / kind), keep_in_memory=False)
        if list(loaded['train']) != train or list(loaded['test']) != sources['val']:
            raise ValueError('HF save/load round trip changed rows')
        write_jsonl(output / f'{kind}_train.jsonl', train)
        counts[kind] = {'train': len(train), 'test_from_validation': len(sources['val']), 'final_test_included': False}
    write_jsonl(output / 'eval_train.jsonl', [r for i, r in enumerate(rows['train']) if i not in excluded])
    write_json(output / 'selection.json', {'excluded_original_train_rows': sorted(i + 1 for i in excluded),
                                         'policy': 'Exclude canonical artist overlap and request cosine >= threshold with either held-out split; preserve validation/final test.'})
    return counts


def halo_source_audit(root):
    """Static source evidence only: do not import or launch Halo on the host."""
    paths = ('halo/data/sources/loading.py', 'halo/data/pipeline/preferences.py',
             'halo/configs/script_arguments.py', 'halo/configs/sft.py', 'halo/cli.py',
             'agent-docs/data/dataset-formats.md', 'pyproject.toml')
    for file in paths:
        if file.endswith('.py'):
            ast.parse((root / file).read_text(encoding='utf-8'))
    project = tomllib.loads((root / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    return {'verification': 'Static source review and schema checks; not a Halo runtime test',
            'repository': 'https://github.com/whitecircle/halo', 'branch': 'competition',
            'commit': subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip(),
            'version': project['version'], 'requires_python': project['requires-python'],
            'files': {p: sha256(root / p) for p in paths},
            'sft_contract': 'prompt: list of role/content messages, including assistant answer; conversation_field=prompt',
            'dpo_contract': 'prompt: messages; chosen/rejected: assistant continuation message lists',
            'loader_contract': 'Local DatasetDict saved with save_to_disk; train/test split names; omit test_size to preserve splits',
            'launcher': 'halo launch', 'runtime_status': 'blocked: no matching Halo Linux image/WSL/Docker installed'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', type=Path, default=Path('data/synthetic/jamendo'))
    ap.add_argument('--eval-dir', type=Path, default=Path('data/evaluation/jamendo'))
    ap.add_argument('--train-eval', type=Path, required=True, help='Fresh seed-42 rebuilt train metadata; stale original is refused')
    ap.add_argument('--catalogue', type=Path, default=Path('data/processed/jamendo/jamendo_catalogue.jsonl'))
    ap.add_argument('--artist-metadata', type=Path, help='Official raw.meta.tsv for stable artist IDs')
    ap.add_argument('--halo-source', type=Path)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--tokenizer', type=Path)
    ap.add_argument('--embedding-model', type=Path)
    ap.add_argument('--semantic-threshold', type=float, default=.95)
    ap.add_argument('--max-length', type=int, default=4096)
    a = ap.parse_args()
    if a.train_eval.resolve() == Path('data/evaluation/jamendo/eval_train.jsonl').resolve():
        ap.error('The original stale eval_train.jsonl must not be used')
    if not 0 < a.semantic_threshold <= 1:
        ap.error('semantic-threshold must be in (0, 1]')
    paths = [a.catalogue, a.train_eval] + [a.data_dir / f'{kind}_{split}.jsonl' for kind in ('sft', 'dpo') for split in SPLITS]
    paths += [a.eval_dir / f'eval_{split}.jsonl' for split in ('val', 'test')]
    if a.artist_metadata:
        paths.append(a.artist_metadata)
    before = {str(p).replace('\\', '/'): sha256(p) for p in paths}
    catalogue = {r['track_id']: r for r in read_jsonl(a.catalogue)}
    identities = artist_metadata(a.artist_metadata) if a.artist_metadata else None
    sft = {s: read_jsonl(a.data_dir / f'sft_{s}.jsonl') for s in SPLITS}
    dpo = {s: read_jsonl(a.data_dir / f'dpo_{s}.jsonl') for s in SPLITS}
    rows = {s: read_jsonl(a.train_eval if s == 'train' else a.eval_dir / f'eval_{s}.jsonl') for s in SPLITS}
    report = {'schema_version': 1, 'python': platform.python_version(), 'catalogue_tracks': len(catalogue), 'input_sha256': before,
              'sources': {'data_dir': a.data_dir.as_posix(), 'eval_dir': a.eval_dir.as_posix(), 'train_eval': a.train_eval.as_posix(),
                          'catalogue': a.catalogue.as_posix(), 'artist_metadata': a.artist_metadata.as_posix() if a.artist_metadata else None},
              'structure': {s: audit_rows(sft[s], dpo[s], rows[s], catalogue) for s in SPLITS},
              'overlap': split_audit(rows, catalogue, identities),
              'token_lengths': {'status': 'not_run'}, 'semantic': {'status': 'not_run'},
              'blockers': ['Competition eligibility and combined-source redistribution require written clarification.',
                           'Official Halo full parser, loader, collator and GPU smoke test pending matching Linux image.']}
    excluded = set()
    if a.tokenizer:
        print('Measuring Qwen token lengths', flush=True)
        report['token_lengths'] = token_audit(sft, dpo, a.tokenizer, a.max_length)
    if a.embedding_model:
        print('Checking request semantic overlap on CPU', flush=True)
        report['semantic'], excluded = semantic_audit(rows, a.embedding_model, a.semantic_threshold, a.report.with_suffix('.semantic.jsonl'))
    if a.halo_source:
        report['halo'] = halo_source_audit(a.halo_source)
    rebuilt_sft = a.train_eval.parent / 'sft_train.jsonl'
    rebuilt_dpo = a.train_eval.parent / 'dpo_train.jsonl'
    if rebuilt_sft.exists() and rebuilt_dpo.exists():
        report['fresh_train_rebuild'] = {'sft_equal': read_jsonl(rebuilt_sft) == sft['train'],
                                        'dpo_equal': read_jsonl(rebuilt_dpo) == dpo['train'],
                                        'stale_original_train_evaluation_used': False}
    heldout_artists = {normalized(c['artist']) for s in ('val', 'test') for r in rows[s] for c in r['candidates'].values()}
    artist_excluded = {i for i, r in enumerate(rows['train']) if any(normalized(c['artist']) in heldout_artists for c in r['candidates'].values())}
    if identities:
        heldout_ids = {identities[i]['ARTIST_ID'] for s in ('val', 'test') for r in rows[s] for i in r['candidate_ids']}
        artist_excluded |= {j for j, r in enumerate(rows['train']) if any(identities[i]['ARTIST_ID'] in heldout_ids for i in r['candidate_ids'])}
    report['train_selection'] = {'artist_overlap_rows': sorted(i + 1 for i in artist_excluded),
                               'semantic_overlap_rows': sorted(i + 1 for i in excluded),
                               'excluded_union_rows': sorted(i + 1 for i in excluded | artist_excluded),
                               'retained_rows': len(rows['train']) - len(excluded | artist_excluded)}
    report['versions'] = {p: importlib.metadata.version(p) for p in ('transformers', 'tokenizers', 'sentence-transformers', 'torch', 'numpy', 'datasets')
                          if importlib.util.find_spec(p.replace('-', '_')) is not None}
    structural_errors = sum(len(v['errors']) for v in report['structure'].values())
    report['limitations'] = ['Semantic scores below the threshold can still contain paraphrases; human playlist quality is unverified.',
                             'Playlist targets and DPO preferences are rule-generated, not human taste judgments.']
    report['original_inputs_unchanged'] = all(sha256(Path(p)) == digest for p, digest in before.items())
    write_report(a.report, report)
    print(json.dumps({'report': str(a.report), 'structure_errors': structural_errors,
                      'retained_training_rows': report['train_selection']['retained_rows'],
                      'original_inputs_unchanged': report['original_inputs_unchanged']}, indent=2))
    if structural_errors or not report['original_inputs_unchanged']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

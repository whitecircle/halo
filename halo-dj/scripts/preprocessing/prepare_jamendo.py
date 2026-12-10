"""Export filtered Halo split files from a completed, fingerprint-verified audit.

Run with Python 3.12 and datasets. No encoder, tokenizer or LLM is loaded.
"""
import argparse
import importlib.metadata
import json
import platform
from pathlib import Path

from scripts.common import read_jsonl
from scripts.preprocessing.validate_jamendo import SPLITS, artist_metadata, audit_rows, prepare, sha256, split_audit, write_report


def verify_report(report):
    if not report['original_inputs_unchanged'] or any(v['errors'] for v in report['structure'].values()):
        raise ValueError('Input audit did not pass')
    for path, digest in report['input_sha256'].items():
        if sha256(path) != digest:
            raise ValueError(f'Input changed since audit: {path}')
    if 'splits' not in report['token_lengths'] or 'cross_split' not in report['semantic']:
        raise ValueError('Tokenizer and semantic checks are required')
    if not report['sources']['artist_metadata']:
        raise ValueError('Stable artist ID metadata is required')
    if any(v['over_limit_rows'] for s in report['token_lengths']['splits'].values()
           for k, v in s.items() if k in ('sft', 'dpo_chosen', 'dpo_rejected')):
        raise ValueError('Over-length rows must be resolved before preparation')
    selection = report['train_selection']
    if not set(selection['excluded_union_rows']) >= set(selection['artist_overlap_rows']) | set(selection['semantic_overlap_rows']):
        raise ValueError('Selection does not exclude every artist and semantic overlap')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--result', type=Path, required=True)
    ap.add_argument('--config-dir', type=Path, default=Path('configs/training'))
    a = ap.parse_args()
    report = json.loads(a.report.read_text(encoding='utf-8'))
    verify_report(report)
    source = report['sources']
    catalogue = {r['track_id']: r for r in read_jsonl(Path(source['catalogue']))}
    identities = artist_metadata(Path(source['artist_metadata']))
    sft = {s: read_jsonl(Path(source['data_dir']) / f'sft_{s}.jsonl') for s in SPLITS}
    dpo = {s: read_jsonl(Path(source['data_dir']) / f'dpo_{s}.jsonl') for s in SPLITS}
    rows = {s: read_jsonl(Path(source['train_eval']) if s == 'train' else Path(source['eval_dir']) / f'eval_{s}.jsonl') for s in SPLITS}
    excluded = {i - 1 for i in report['train_selection']['excluded_union_rows']}
    if any(i < 0 or i >= len(rows['train']) for i in excluded):
        raise ValueError('Invalid excluded row index')
    filtered = {**rows, 'train': [r for i, r in enumerate(rows['train']) if i not in excluded]}
    overlap = split_audit(filtered, catalogue, identities)
    if any(v for pair in overlap['cross_split'].values() for k, v in pair.items() if k != 'punctuation_folded_artists'):
        raise ValueError('Prepared rows still overlap across splits')
    for split in SPLITS:
        ss = [r for i, r in enumerate(sft[split]) if split != 'train' or i not in excluded]
        dd = [r for i, r in enumerate(dpo[split]) if split != 'train' or i not in excluded]
        if audit_rows(ss, dd, filtered[split], catalogue)['errors']:
            raise ValueError('Prepared structure validation failed')
    import yaml
    configs = {}
    for kind in ('sft', 'dpo'):
        path = a.config_dir / f'{kind}-qwen3-4b-dj-lora.yaml'
        config = yaml.safe_load(path.read_text(encoding='utf-8'))
        if Path(config['dataset']).resolve() != (a.out / kind).resolve() or config.get('test_size') is not None:
            raise ValueError(f'{path} must point to the prepared DatasetDict without test_size')
        if config['max_length'] < max(v[f'dpo_{side}']['max'] for v in report['token_lengths']['splits'].values() for side in ('chosen', 'rejected')):
            raise ValueError(f'{path} max_length is too short')
        configs[kind] = {'sha256': sha256(path), 'dataset': config['dataset'], 'max_length': config['max_length'],
                         'test_size': config.get('test_size'), 'dataset_path_verified': True,
                         'full_halo_parser_verified': False}
    counts = prepare(rows, sft, dpo, excluded, a.out)
    verify_report(report)
    result = {'audit_sha256': sha256(a.report), 'python': platform.python_version(),
              'versions': {p: importlib.metadata.version(p) for p in ('datasets', 'pyarrow', 'numpy', 'pandas')},
              'prepared': counts, 'overlap': overlap, 'structural_errors': 0,
              'configs': configs,
              'train_heldout_semantic_pairs_at_threshold': 0,
              'validation_test_semantic_pairs_at_threshold': report['semantic']['cross_split']['val_vs_test']['pairs_at_threshold'],
              'original_inputs_unchanged': True,
              'output_files_sha256': {p.relative_to(a.out).as_posix(): sha256(p) for p in sorted(a.out.rglob('*')) if p.is_file()},
              'blockers': report['blockers']}
    write_report(a.result, result)
    print(json.dumps({'prepared': counts, 'result': str(a.result)}, indent=2))


if __name__ == '__main__':
    main()

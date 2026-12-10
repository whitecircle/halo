"""Validate complete, aligned SFT/DPO/evaluation splits without modifying datasets.

Use --train-eval for fresh metadata; the original stale eval_train is refused.
Exact length verification requires --tokenizer. All three DPO splits are checked.
"""
import argparse
import collections
import json
import statistics
from pathlib import Path

from scripts.common import read_jsonl
from scripts.generation.build_dataset import artist_identity, load_catalogue, norm, violations
from scripts.preprocessing.validate_jamendo import audit_rows, messages, playlist, write_report

SPLITS = ('train', 'val', 'test')


def load(path):
    path = Path(path)
    return read_jsonl(path) if path.exists() else None


def request_of(prompt):
    return prompt[1]['content'].split('\n\n')[0]


def base_request(text):
    import re
    text = re.split(r'(\. \d+ songs\.| — \d+ tracks please\.|\. Give me \d+\.)$', text)[0]
    return re.split(r', but no | \(please avoid |, nothing ', text)[0]


def check_format(sft, dpo):
    errors = collections.Counter()
    for row in sft:
        try:
            messages(row['prompt'], ['system', 'user', 'assistant'])
            playlist(row['prompt'][-1]['content'])
        except (KeyError, TypeError, ValueError, IndexError):
            errors['sft_bad_structure_or_answer'] += 1
    for row in dpo:
        try:
            messages(row['prompt'], ['system', 'user'])
            for side in ('chosen', 'rejected'):
                messages(row[side], ['assistant'])
                playlist(row[side][0]['content'])
        except (KeyError, TypeError, ValueError, IndexError):
            errors['dpo_bad_structure_or_answer'] += 1
    return dict(errors)


def check_dpo(dpo, ev, catalogue):
    result = {'rows': len(dpo), 'chosen_ok': 0, 'rejected_differs': 0, 'rejected_breaks_rule': 0, 'errors': []}
    if len(dpo) != len(ev):
        result['errors'].append('DPO and evaluation row counts differ')
    for index, (pair, row) in enumerate(zip(dpo, ev), 1):
        try:
            if pair['prompt'] != row['prompt']:
                raise ValueError('Prompt differs from evaluation metadata')
            candidates = [catalogue[i] for i in row['candidate_ids']]
            chosen, rejected = (playlist(pair[side][0]['content']) for side in ('chosen', 'rejected'))
            ids = lambda songs: [s['id'] for s in songs]
            to_songs = lambda songs: [catalogue.get(s['id'], {'track_id': s['id'], 'artist': '?', 'moods': [], 'genres': []}) for s in songs]
            result['chosen_ok'] += not violations(to_songs(chosen), candidates, row)
            result['rejected_differs'] += ids(chosen) != ids(rejected)
            result['rejected_breaks_rule'] += bool(violations(to_songs(rejected), candidates, row))
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            result['errors'].append(f'row {index}: {exc}')
    return result


def check_leakage(evaluations, catalogue):
    indexes = {}
    for split, rows in evaluations.items():
        tracks = {i for row in rows for i in row['candidate_ids']}
        indexes[split] = {'requests': {norm(request_of(r['prompt'])) for r in rows}, 'songs': tracks,
                          'artists': {artist_identity(catalogue[i]) for i in tracks}}
    return {f'{a}_vs_{b}': {f'shared_{key}': len(indexes[a][key] & indexes[b][key]) for key in indexes[a]}
            for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test'))}


def check_near_duplicates(splits, threshold):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    texts = {sp: sorted({base_request(request_of(r['prompt'])) for r in rows}) for sp, rows in splits.items()}
    vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), lowercase=True)
    vectorizer.fit([t for values in texts.values() for t in values])
    result = {}
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        sim = cosine_similarity(vectorizer.transform(texts[b]), vectorizer.transform(texts[a]))
        result[f'{a}_vs_{b}'] = {'pairs_above_threshold': int((sim.max(axis=1) >= threshold).sum()),
                                'of_requests': len(texts[b])}
    return result


def length_stats(values, unit):
    if not values:
        raise ValueError('Cannot measure an empty dataset')
    values = sorted(values)
    quantile = lambda p: values[min(len(values) - 1, int(p * len(values)))]
    return {'unit': unit, 'min': values[0], 'median': int(statistics.median(values)),
            'p95': quantile(.95), 'p99': quantile(.99), 'max': values[-1]}


def lengths(sft, tokenizer):
    if tokenizer is not None:
        # Transformers 5 returns BatchEncoding from tokenize=True; len() would count fields.
        texts = [tokenizer.apply_chat_template(r['prompt'], tokenize=False, add_generation_prompt=False) for r in sft]
        values = [len(tokenizer(text, add_special_tokens=False)['input_ids']) for text in texts]
        return length_stats(values, 'tokens')
    return length_stats([sum(len(m['content']) for m in r['prompt']) for r in sft], 'characters')


def dpo_lengths(dpo, tokenizer):
    return {side: lengths([{'prompt': r['prompt'] + r[side]} for r in dpo], tokenizer) for side in ('chosen', 'rejected')}


def with_catalogue_identity(rows, catalogue):
    """Copy rows so evaluation candidates carry the catalogue's artist_id.

    score_row reads row['candidates'] while violations and leakage read the catalogue;
    both must resolve artists the same way. Input files are not modified."""
    out = []
    for row in rows:
        candidates = row.get('candidates') if isinstance(row, dict) else None
        if isinstance(candidates, dict):
            row = dict(row, candidates={i: dict(c, artist_id=catalogue[i].get('artist_id'))
                                        if i in catalogue and isinstance(c, dict) else c
                                        for i, c in candidates.items()})
        out.append(row)
    return out


def file_blockers(sft, dpo, evaluations):
    errors = []
    for split in SPLITS:
        values = {'sft': sft.get(split), 'dpo': dpo.get(split), 'eval': evaluations.get(split)}
        for kind, rows in values.items():
            if not rows:
                errors.append(f'{split}: {kind} file is missing or empty')
        if all(rows is not None for rows in values.values()) and len({len(r) for r in values.values()}) != 1:
            errors.append(f'{split}: SFT/DPO/evaluation row counts differ')
    return errors


def render(report, args):
    lines = ['# Dataset validation report', '', '**Blocking problems:**' if report['blockers'] else '**Automated data checks passed.**']
    lines += [f'- {b}' for b in report['blockers']]
    lines += ['', '## Inputs', '', 'All paths and SHA-256 fingerprints are recorded in the accompanying JSON report.',
              'This report checks data only; it does not verify Halo runtime compatibility or licensing.',
              '', '## Files', '', '| Split | SFT | DPO | Evaluation |', '|---|---:|---:|---:|']
    lines += [f"| {s} | {v['sft']} | {v['dpo']} | {v['eval']} |" for s, v in report['files'].items()]
    for section in ('structure', 'dpo_pairs', 'leakage', 'near_duplicates', 'lengths', 'dpo_lengths'):
        if section in report:
            lines += ['', f'## {section.replace("_", " ").title()}', '', '```json', json.dumps(report[section], ensure_ascii=False, indent=2), '```']
    lines += ['', 'Character TF-IDF flags are lexical similarity checks, not a proof of semantic separation.',
              'Original datasets were read only. Targets are rule-generated, not human preferences.']
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', '--data-dir', dest='data', type=Path, default=Path('data/synthetic/jamendo'))
    ap.add_argument('--train-data-dir', type=Path, help='Use the prepared train JSONLs while retaining original held-out files')
    ap.add_argument('--eval-dir', type=Path, default=Path('data/evaluation/jamendo'))
    ap.add_argument('--train-eval', type=Path, required=True)
    ap.add_argument('--catalogue', type=Path, required=True)
    ap.add_argument('--artist-metadata', type=Path)
    ap.add_argument('--out', type=Path, default=Path('reports/dataset_validation.md'))
    ap.add_argument('--tokenizer', default='', help='Local pinned Qwen tokenizer folder or explicit Hub ID')
    ap.add_argument('--max_len', type=int, default=4096)
    ap.add_argument('--near_dup_threshold', type=float, default=.9)
    args = ap.parse_args()
    if args.train_eval.resolve() == Path('data/evaluation/jamendo/eval_train.jsonl').resolve():
        ap.error('Do not use the original stale eval_train.jsonl; supply fresh, matching metadata')
    if args.max_len < 1 or not 0 < args.near_dup_threshold <= 1:
        ap.error('Require max_len > 0 and 0 < near_dup_threshold <= 1')
    catalogue = {s['track_id']: s for s in load_catalogue(args.catalogue, args.artist_metadata)}
    paths = {kind: {s: ((args.train_data_dir or args.data) if s == 'train' else args.data) / f'{kind}_{s}.jsonl'
                    for s in SPLITS} for kind in ('sft', 'dpo')}
    paths['eval'] = {s: args.train_eval if s == 'train' else args.eval_dir / f'eval_{s}.jsonl' for s in SPLITS}
    datasets = {kind: {s: load(path) for s, path in values.items()} for kind, values in paths.items()}
    from scripts.preprocessing.validate_jamendo import sha256
    inputs = [p for values in paths.values() for p in values.values()] + [args.catalogue]
    if args.artist_metadata:
        inputs.append(args.artist_metadata)
    fingerprints = {p.as_posix(): sha256(p) for p in inputs if p.exists()}
    sft, dpo, evaluations = (datasets[k] for k in ('sft', 'dpo', 'eval'))
    report = {'files': {s: {k: len(v[s] or []) for k, v in datasets.items()} for s in SPLITS},
              'input_sha256': fingerprints, 'blockers': file_blockers(sft, dpo, evaluations)}
    if not report['blockers']:
        evaluations = {s: with_catalogue_identity(rows, catalogue) for s, rows in evaluations.items()}
        report['structure'] = {s: audit_rows(sft[s], dpo[s], evaluations[s], catalogue) for s in SPLITS}
        for s, result in report['structure'].items():
            if result['errors']:
                report['blockers'].append(f'{s}: {len(result["errors"])} structural or response errors')
        if not report['blockers']:
            report['dpo_pairs'] = {s: check_dpo(dpo[s], evaluations[s], catalogue) for s in SPLITS}
            for s, result in report['dpo_pairs'].items():
                if result['errors'] or any(result[k] != result['rows'] for k in ('chosen_ok', 'rejected_differs', 'rejected_breaks_rule')):
                    report['blockers'].append(f'{s}: DPO pair rule validation failed')
            report['leakage'] = check_leakage(evaluations, catalogue)
            for pair, overlap in report['leakage'].items():
                if any(overlap.values()):
                    report['blockers'].append(f'{pair}: split overlap {overlap}')
            try:
                report['near_duplicates'] = check_near_duplicates(sft, args.near_dup_threshold)
            except ImportError:
                report['blockers'].append('Near-duplicate check unavailable: install requirements-validation.txt')
            tokenizer = None
            if args.tokenizer:
                try:
                    from transformers import AutoTokenizer
                    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
                    folder = Path(args.tokenizer)
                    revision = folder / 'revision.txt'
                    report['tokenizer'] = {'source': args.tokenizer,
                        'revision': revision.read_text(encoding='utf-8').strip() if revision.exists() else None,
                        'files_sha256': {p.name: sha256(p) for p in sorted(folder.glob('*.json'))}}
                except Exception as exc:
                    report['blockers'].append(f'Tokenizer could not be loaded: {exc}')
            else:
                report['blockers'].append('Exact token lengths not verified: supply --tokenizer')
            report['lengths'] = {s: lengths(sft[s], tokenizer) for s in SPLITS}
            report['dpo_lengths'] = {s: dpo_lengths(dpo[s], tokenizer) for s in SPLITS}
            if tokenizer is not None:
                for s in SPLITS:
                    for side, measured in {'sft': report['lengths'][s], **report['dpo_lengths'][s]}.items():
                        if measured['max'] > args.max_len:
                            report['blockers'].append(f'{s}/{side}: {measured["max"]} tokens exceeds {args.max_len}')
    report['original_inputs_unchanged'] = all(sha256(path) == digest for path, digest in fingerprints.items())
    if not report['original_inputs_unchanged']:
        report['blockers'].append('An input file changed during validation')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(report, args), encoding='utf-8', newline='\n')
    write_report(args.out.with_suffix('.json'), report)
    print(json.dumps({'report': str(args.out), 'blockers': report['blockers']}, indent=2))
    raise SystemExit(1 if report['blockers'] else 0)


if __name__ == '__main__':
    main()

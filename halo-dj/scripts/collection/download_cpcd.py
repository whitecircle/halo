"""Pin and verify the official CPCD Git snapshot without replacing raw files."""
import argparse
import hashlib
import subprocess
from pathlib import Path
from scripts.common import write_json

VERSION = 'db633b012aa9607598cd635db9e7f7623e812767'

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', default=VERSION)
    args = parser.parse_args()
    path = Path('data/raw/cpcd')
    if not (path / '.git').exists():
        if path.exists() and any(path.iterdir()):
            raise SystemExit('Nonempty destination without Git metadata; refusing to overwrite')
        subprocess.run(['git', 'clone', 'https://github.com/google-research-datasets/cpcd.git', str(path)], check=True)
    commit = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != args.revision:
        raise SystemExit(f'Expected {args.revision}, found {commit}; use a separate snapshot directory')
    hashes = {str(f.relative_to(path)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((path / 'data').glob('*.jsonl'))}
    write_json(path / 'manifest.json', {'repository': 'https://github.com/google-research-datasets/cpcd', 'commit': commit, 'sha256': hashes})

if __name__ == '__main__':
    main()

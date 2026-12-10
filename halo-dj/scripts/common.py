"""Shared UTF-8 IO and conservative, cached HTTP collection."""
import hashlib
import json
import logging
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

RAW = Path('data/raw/cpcd/data')
SPLITS = {'dev': 'dev', 'train': 'dev.train', 'val': 'dev.val', 'test': 'test'}

def replace_file(temporary: Path, path: Path) -> None:
    """Allow transient Windows scanner/file-sharing locks to clear."""
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(.2 * (attempt + 1))

def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]

def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    replace_file(temporary, path)

def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    replace_file(temporary, path)

def load_checkpoint(path: Path, key: str = 'track_id') -> dict:
    """Last row per key from an append-only checkpoint.

    A final line without a newline is a write cut short by an interruption; it is
    removed from the file so that later appends start on a clean line."""
    if not path.exists():
        return {}
    data = path.read_bytes()
    if data and not data.endswith(b'\n'):
        data = data[:data.rfind(b'\n') + 1]
        with path.open('r+b') as stream:
            stream.truncate(len(data))
    rows = {}
    for line in data.decode('utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row[key]] = row
    return rows

class JsonlAppender:
    """Append one row per line and flush it, so a long run never rewrites its output."""
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open('a', encoding='utf-8', newline='\n')

    def write(self, row: dict) -> None:
        self.stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        self.stream.flush()

    def __enter__(self) -> 'JsonlAppender':
        return self

    def __exit__(self, *_: object) -> None:
        self.stream.close()

def conversations(split: str) -> list[dict]:
    return read_jsonl(RAW / f'cpcd_v1.dialogs.{SPLITS[split]}.jsonl')

def normalize(value: str) -> str:
    """Keep accents and version qualifiers; normalize only case and whitespace."""
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())

class Client:
    """One request at a time; successful and absent responses cached, errors retriable."""
    def __init__(self, directory: str, agent: str, interval: float = 1.1):
        self.directory, self.agent, self.interval = Path(directory), agent, interval
        self.last = 0.0

    def get(self, url: str) -> dict:
        path = self.directory / (hashlib.sha256(url.encode()).hexdigest() + '.json')
        if path.exists():
            return json.loads(path.read_text(encoding='utf-8'))
        for attempt in range(4):
            time.sleep(max(0, self.interval - (time.monotonic() - self.last)))
            self.last = time.monotonic()
            try:
                with urlopen(Request(url, headers={'User-Agent': self.agent, 'Accept': 'application/json'}), timeout=30) as response:
                    result = {'status': 'ok', 'url': url, 'fetched_at': datetime.now(timezone.utc).isoformat(), 'data': json.load(response)}
                write_json(path, result)
                return result
            except HTTPError as error:
                if error.code == 404:
                    result = {'status': 'missing', 'url': url, 'http_status': 404, 'fetched_at': datetime.now(timezone.utc).isoformat()}
                    write_json(path, result)
                    return result
                if error.code not in (429, 500, 502, 503, 504):
                    return {'status': 'error', 'url': url, 'error': str(error)}
                delay = max(2 ** attempt, int(error.headers.get('Retry-After', '0')) if error.headers.get('Retry-After', '').isdigit() else 0)
            except (URLError, TimeoutError, OSError, ValueError) as error:
                logging.warning('%s: %s', url, error)
                delay = 2 ** attempt
            if attempt < 3:
                time.sleep(delay)
        return {'status': 'error', 'url': url, 'error': 'retry budget exhausted'}

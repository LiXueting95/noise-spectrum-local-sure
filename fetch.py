"""Fetch unmodified test sets and weights. Verify Git object IDs or SHA-256."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess

def fetch(item):
    name, (url, expected) = item
    path = Path('data', name)
    path.parent.mkdir(exist_ok=True, parents=True)
    content = path.read_bytes() if path.exists() else subprocess.check_output(
        ['curl', '-fsSL', '--retry', '4', '--max-time', '90', url])
    digest = (hashlib.sha1(f'blob {len(content)}\0'.encode() + content)
              if len(expected) == 40 else hashlib.sha256(content))
    if digest.hexdigest() != expected:
        raise ValueError(f'Wrong digest for {name}. Remove the file and retry.')
    if not path.exists():
        path.write_bytes(content)
    return name

if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=6) as pool:
        verified = list(pool.map(fetch, json.loads(Path('assets.json').read_text()).items()))
        print(f'Verified {len(verified)} assets.')

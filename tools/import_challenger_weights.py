"""Verify the four supplied challenger-study weights against Git evidence.

Only named weight members are copied; archive paths and pickle payloads are
never executed. Output weights must remain outside the repository.
Author: 陈博文 2260031814.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


def expected_weights(root):
    expected = {}
    for seed in (1, 2, 3):
        record = json.loads((root / f'runs/pong-budget-5m-seed{seed}/verification.json').read_text(encoding='utf-8'))
        expected[f'agent-pong-5m-seed{seed}.pt'] = record['checkpoint_sha256']
    freeze = json.loads((root / 'docs/evidence/pong-imitation/formal/formal-freeze.json').read_text(encoding='utf-8'))
    expected['agent-29102.pt'] = freeze['students']['29102']['sha256']
    return expected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--audit', type=Path, required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = args.out.resolve()
    if out.is_relative_to(root):
        p.error('--out must be outside the repository')
    expected = expected_weights(root)
    results = []
    with args.archive.open('rb') as handle:
        archive_hash = hashlib.file_digest(handle, 'sha256').hexdigest()
    with zipfile.ZipFile(args.archive) as archive:
        names = archive.namelist()
        for name, want in expected.items():
            if names.count(name) != 1:
                raise ValueError(f'Missing or duplicate archive member: {name}')
            info = archive.getinfo(name)
            if info.file_size > 100_000_000:
                raise ValueError(f'Unexpected weight size: {name}')
            with archive.open(name) as handle:
                actual = hashlib.file_digest(handle, 'sha256').hexdigest()
            if actual != want:
                raise ValueError(f'Hash mismatch: {name}')
            results.append({'name': name, 'bytes': info.file_size, 'sha256': actual, 'matches_git_evidence': True})
        out.mkdir(parents=True, exist_ok=True)
        for row in results:
            destination = out / row['name']
            if destination.exists():
                with destination.open('rb') as handle:
                    if hashlib.file_digest(handle, 'sha256').hexdigest() != row['sha256']:
                        raise ValueError(f'Existing destination differs: {destination.name}')
                continue
            with archive.open(row['name']) as source, destination.open('xb') as target:
                shutil.copyfileobj(source, target)
    audit = {'date': '2026-12-06', 'author': '陈博文 2260031814', 'archive_sha256': archive_hash,
             'weights': results, 'scope': '5M target seeds 1-3 and student 29102; not the canonical 2.5M weight set'}
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(audit, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

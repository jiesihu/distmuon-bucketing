"""Validate portable links, public-content hygiene, and published data integrity."""
import csv
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def main():
    files = [p for p in ROOT.rglob('*') if p.is_file() and
             not any(part in {'.git', '__pycache__', '_preview'} for part in p.relative_to(ROOT).parts)]
    problems = []
    sensitive = [
        r'gh[pousr]_[A-Za-z0-9]{20,}', r'github_pat_[A-Za-z0-9_]{20,}',
        r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',
        r'(?i)[A-Z]:[/\\](?:Users|data)[/\\]',
        r'(?<![\d.])10\.90\.\d+\.\d+', r'/data/h\d+/', r'h00988349',
    ]
    for p in files:
        if p.suffix not in {'.py','.md','.json','.csv','.toml','.svg','.yml'}:
            continue
        text = p.read_text(encoding='utf-8')
        # This checker contains pattern literals, not any of the sensitive values.
        if p.name != 'check_publication.py' and any(re.search(s, text) for s in sensitive):
            problems.append(f'Sensitive-content pattern: {p.relative_to(ROOT)}')
        if p.suffix == '.md':
            for link in re.findall(r'\]\(([^)]+)\)', text):
                if '://' in link or link.startswith('#'):
                    continue
                if not (p.parent / link.split('#')[0]).exists():
                    problems.append(f'Broken link in {p.relative_to(ROOT)}: {link}')
        if p.suffix == '.svg':
            ET.fromstring(text)
        if p.stat().st_size > 5_000_000:
            problems.append(f'Unexpectedly large file: {p.relative_to(ROOT)}')
    provenance = json.loads((ROOT/'results/provenance.json').read_text())
    for rel, expected in provenance['public_sha256'].items():
        actual = hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
        if actual != expected:
            problems.append(f'Provenance mismatch: {rel}')
    with (ROOT/'results/measured.csv').open(newline='',encoding='utf-8') as f:
        measured = list(csv.DictReader(f))
    assert len(measured) == 12
    for row in measured:
        expected = 100*(1-float(row['candidate_ms'])/float(row['baseline_ms']))
        assert abs(expected-float(row['reduction_percent'])) < 1e-9
    assert len(list((ROOT/'docs/images').glob('*.svg'))) == 7
    if problems:
        raise SystemExit('\n'.join(problems))
    print(f'PASS: {len(files)} files; local links, SVG XML, public-content scan and data hashes.')


if __name__ == '__main__':
    main()

"""Verify and replay the published CPU numerical-reporting package."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def verify():
    manifest = json.loads((ROOT / 'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
    for name, expected in manifest['files'].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT.resolve()):
            raise ValueError('Manifest path escapes repository: ' + name)
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected:
            raise ValueError('File differs from the published version: ' + name)
    print('Verified', len(manifest['files']), 'published files.', flush=True)


def run(script):
    subprocess.run([sys.executable, '-X', 'utf8', str(ROOT / 'reporting/scripts' / script)],
                   cwd=ROOT / 'reporting', check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['verify', 'tables', 'figures', 'report'])
    args = parser.parse_args()
    verify()
    if args.command in ['tables', 'figures', 'report']:
        run('analyze_results.py')
    if args.command in ['tables', 'report']:
        run('render_tables.py')
    if args.command in ['figures', 'report']:
        run('make_figures.py')
    if args.command != 'verify':
        verify()


if __name__ == '__main__':
    main()

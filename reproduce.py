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
    # Keep archival newline bytes when replaying a Windows-generated report on
    # another OS. A candidate is accepted only if its full published hash matches.
    manifest = json.loads((ROOT / 'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
    for name, ending in manifest.get('generated_text_line_endings', {}).items():
        path = ROOT / name
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == manifest['files'][name]:
            continue
        candidate = data.replace(b'\r\n', b'\n')
        if ending == 'CRLF':
            candidate = candidate.replace(b'\n', b'\r\n')
        if hashlib.sha256(candidate).hexdigest() == manifest['files'][name]:
            path.write_bytes(candidate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['verify', 'tables', 'figures', 'report'])
    args = parser.parse_args()
    verify()
    if args.command in ['tables', 'figures', 'report']:
        run('analyze_results.py')
        run('analyze_utility.py')
        run('analyze_extension.py')
    if args.command in ['tables', 'report']:
        run('render_tables.py')
        run('render_utility_tables.py')
        run('render_extension_tables.py')
    if args.command in ['figures', 'report']:
        run('make_figures.py')
        run('make_utility_figure.py')
        run('make_extension_figure.py')
    if args.command != 'verify':
        verify()


if __name__ == '__main__':
    main()

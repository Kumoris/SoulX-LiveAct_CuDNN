"""Create one Python 3.10 environment for local dual-Hopper reproduction."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 10):
        raise ValueError('Use Python 3.10; the pinned runtime and host tracing target CPython 3.10')
    for binary in ('sox', 'ffmpeg', 'ffprobe', 'curl', 'ldd', 'stat'):
        if not shutil.which(binary):
            raise FileNotFoundError('Install '+binary+' and add it to PATH')
    python = ROOT/'.venv/bin/python'
    commands = []
    if not python.exists():
        commands.append([sys.executable, '-m', 'venv', str(ROOT/'.venv')])
    commands += [
        [str(python), '-m', 'pip', 'install', '--index-url', 'https://download.pytorch.org/whl/cu128',
         'torch==2.8.0', 'torchaudio==2.8.0', 'torchvision==0.23.0'],
        [str(python), '-m', 'pip', 'install', '-r', str(ROOT/'requirements.txt')],
        [str(python), '-m', 'pip', 'check'],
        [str(python), '-m', 'tools.run', 'imports'],
    ]
    for command in commands:
        print(' '.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()

"""Download frozen model files or verify a transferred copy, once per installation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            value.update(chunk)
    return value.hexdigest()


def stat_identity(path):
    s = Path(path).stat()
    return dict(size=s.st_size, mtime_ns=s.st_mtime_ns, inode=s.st_ino, device=s.st_dev)


STUDENT_MODEL = 'models/LiveAct-ffn12288-distilled-830345'


def manifest_path(student):
    return ROOT/'deployment'/('student-830345.json' if student else 'model-manifest.json')


def receipt_path(student):
    return ROOT/'runs/models'/('student-830345.json' if student else 'verified.json')


def entries(student=False):
    return json.loads(manifest_path(student).read_text())['files']


def verified_receipt(student=False):
    path = receipt_path(student)
    if not path.is_file():
        raise ValueError('Run python -m tools.models verify' + (' --student' if student else '') + ' first')
    receipt = json.loads(path.read_text())
    if receipt['manifest_sha256'] != digest(manifest_path(student)):
        raise ValueError('Model manifest changed; run tools.models verify')
    expected_paths = {row['path'] for row in entries(student)}
    if student:
        actual_weights = {p.relative_to(ROOT).as_posix() for p in (ROOT/STUDENT_MODEL).glob('*.safetensors')}
        if actual_weights != {p for p in expected_paths if p.endswith('.safetensors')}:
            raise ValueError('Student safetensors differ from the 830345 file list')
    if set(receipt['identities']) != expected_paths:
        raise ValueError('Incomplete model verification receipt')
    for name, identity in receipt['identities'].items():
        if stat_identity(ROOT/name) != identity:
            raise ValueError('Model file changed; run tools.models verify: '+name)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('download', 'verify'))
    parser.add_argument('--student', action='store_true', help='Verify the locally supplied distilled 830345 checkpoint')
    args = parser.parse_args()
    student = args.student
    if student and args.action == 'download':
        parser.error('Student 830345 is locally supplied; use verify --student')
    identities = {}
    for row in entries(student):
        path = ROOT/row['path']
        if args.action == 'download' and not path.exists():
            directory = 'models/LiveAct' if row['repo'] == 'Soul-AILab/LiveAct' else 'models/chinese-wav2vec2-base'
            name = str(Path(row['path']).relative_to(directory))
            url = f"https://modelscope.cn/models/{row['repo']}/resolve/{row['revision_requested']}/{quote(name)}"
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name+'.partial')
            subprocess.run(['curl', '--fail', '--location', '--continue-at', '-', '--output', str(partial), url], check=True)
            if partial.stat().st_size != row['size'] or digest(partial) != row['sha256']:
                raise ValueError('Downloaded file differs from the frozen model: '+row['path'])
            partial.replace(path)
        if not path.is_file() or path.stat().st_size != row['size']:
            raise ValueError('Model missing or wrong size: '+row['path'])
        before = stat_identity(path)
        if digest(path) != row['sha256'] or stat_identity(path) != before:
            raise ValueError('Model SHA mismatch or file changed during verification: '+row['path'])
        identities[row['path']] = before
        print('verified', row['path'], flush=True)
    output = receipt_path(student)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(manifest_sha256=digest(manifest_path(student)),
                                     identities=identities), indent=2)+'\n')
    print(f'Verified {len(identities)} model files. Launches check identities without rehashing weights.')


if __name__ == '__main__':
    main()

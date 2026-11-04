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


def entries():
    return json.loads((ROOT/'deployment/model-manifest.json').read_text())['files']


def verified_receipt():
    path = ROOT/'runs/models/verified.json'
    if not path.is_file():
        raise ValueError('Run python -m tools.models verify first')
    receipt = json.loads(path.read_text())
    if receipt['manifest_sha256'] != digest(ROOT/'deployment/model-manifest.json'):
        raise ValueError('Model manifest changed; run tools.models verify')
    if set(receipt['identities']) != {row['path'] for row in entries()}:
        raise ValueError('Incomplete model verification receipt')
    for name, identity in receipt['identities'].items():
        if stat_identity(ROOT/name) != identity:
            raise ValueError('Model file changed; run tools.models verify: '+name)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('download', 'verify'))
    args = parser.parse_args()
    identities = {}
    for row in entries():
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
    output = ROOT/'runs/models/verified.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(manifest_sha256=digest(ROOT/'deployment/model-manifest.json'),
                                     identities=identities), indent=2)+'\n')
    print(f'Verified {len(identities)} model files. Launches check identities without rehashing weights.')


if __name__ == '__main__':
    main()

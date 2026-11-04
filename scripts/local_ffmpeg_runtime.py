"""Stage an identical private FFmpeg dependency closure on node-local XFS."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dependencies(binary, env=None):
    text = subprocess.check_output(['ldd', str(binary)], env=env, text=True)
    if 'not found' in text: raise ValueError('Unresolved FFmpeg dependency')
    return {name: Path(path) for name,path in re.findall(r'^\s*(\S+) => (/\S+) \(',text,re.M)}


def stage(source, directory):
    start=time.monotonic();source=Path(source).resolve();directory=Path(directory).resolve()
    filesystem = subprocess.check_output(['stat','-f','-c','%T',str(directory)],text=True).strip()
    if filesystem not in {'xfs', 'ext2/ext3', 'ext4', 'btrfs', 'tmpfs', 'overlayfs'}:
        raise ValueError('Use node-local Linux storage for --runtime-dir; found '+filesystem)
    prefix=source.parent.parent
    (directory/'bin').mkdir();(directory/'lib').mkdir()
    original=dependencies(source)
    # This packaged FFmpeg links SDL2-compat, which dlopens SDL3 even for
    # -version. Its declared ELF closure alone is insufficient (760590).
    late_roots=[prefix/'lib/libSDL3.so.0'] if (prefix/'lib/libSDL3.so.0').exists() else []
    closures={str(source):original,**{str(p):dependencies(p) for p in late_roots}}
    mapping={str(source):'bin/ffmpeg'}
    mapping.update({str(p):'lib/'+p.name for p in late_roots})
    for closure in closures.values():
        for name,path in closure.items():
            if path.is_relative_to(prefix): mapping[str(path)]='lib/'+name
    for src,dst in mapping.items():
        if not (directory/dst).exists():shutil.copy2(src,directory/dst)
        if sha(src)!=sha(directory/dst):raise ValueError('Runtime copy changed bytes')
    library_path=str(directory/'lib')+((':'+os.environ['LD_LIBRARY_PATH']) if os.environ.get('LD_LIBRARY_PATH') else '')
    env=dict(os.environ,LD_LIBRARY_PATH=library_path)
    local_closures={}
    for root,closure in closures.items():
        local=dependencies(directory/mapping[root],env);local_closures[root]=local
        if closure.keys()!=local.keys():raise ValueError('Dependency closure changed')
        for name,path in closure.items():
            expected=directory/'lib'/name if str(path) in mapping else path
            if local[name].resolve()!=expected.resolve():raise ValueError('Unexpected library resolution: '+name)
            if sha(path)!=sha(local[name]):raise ValueError('Resolved library bytes changed: '+name)
    before=subprocess.check_output([str(source),'-version'])
    after=subprocess.check_output([str(directory/'bin/ffmpeg'),'-version'],env=env)
    if before!=after:raise ValueError('FFmpeg build/configuration changed')
    report=dict(source=str(source),binary=str(directory/'bin/ffmpeg'),library_path=library_path,
                filesystem=filesystem,staging_seconds=time.monotonic()-start,
                unique_local_files=len(set(mapping.values())),
                unique_local_bytes=sum((directory/dst).stat().st_size for dst in set(mapping.values())),
                files=[dict(source=src,local=str(directory/dst),sha256=sha(src),bytes=(directory/dst).stat().st_size)
                       for src,dst in mapping.items()],
                original_dependencies={k:str(v) for k,v in original.items()},
                local_dependencies={k:str(v) for k,v in local_closures[str(source)].items()},
                late_loaded_roots=[str(p) for p in late_roots],
                late_dependencies={root:{k:str(v) for k,v in closure.items()} for root,closure in closures.items() if root!=str(source)},
                version=before.decode(),
                limitation='Copying reads and warms source pages; not a controlled cold-cache comparison.')
    return report

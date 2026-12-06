"""Render one 0.5–15 s speech sample with the resident B5 worker and shared RGB."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import wave

from scripts.baseline_comparison_config import write
from scripts.baseline_comparison_worker import Worker
from scripts.local_ffmpeg_runtime import stage
from tools.benchmark import signature, verified_source
from tools.models import verified_receipt
from tools.run import ROOT, environment, prepare_case


def run(args):
    output = args.output.resolve()
    prepared = prepare_case(args.input, output, min_seconds=0.5)
    template = json.loads(prepared.read_text())
    with wave.open(template[0]['audio']) as wav:
        audio = wav.readframes(wav.getnframes())
    modes = ['serial', 'published'] if args.compare else [args.export]
    plan = dict(source_sha256=verified_source(ROOT), short_speech=dict(student=args.student),
                common=dict(size='416*720', fps=20, steps=3, seed=42, kv='full BF16',
                            audio_handoff_ms=100, deferred_sox_wait=True, omp_num_threads=4))
    write(output/'plan.json', dict(plan, modes=modes, pcm_samples=len(audio)//2, dry_run=args.dry_run))
    if args.dry_run:
        return

    audit = verified_receipt()
    if args.student:
        student_audit = verified_receipt(student=True)
        audit = dict(audit, identities={**audit['identities'], **student_audit['identities']})
    os.environ.update(environment(), OMP_NUM_THREADS='4')
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg or not shutil.which('sox') or not shutil.which('ffprobe'):
        raise FileNotFoundError('Put ffmpeg, ffprobe and sox on PATH')
    result = dict(status='running', student=args.student, requests=[])
    write(output/'result.json', result)
    try:
        with tempfile.TemporaryDirectory(dir=args.runtime_dir, prefix='liveact-ffmpeg-') as local:
            runtime = stage(ffmpeg, local)
            worker = Worker(ROOT, output/'worker-run', template, plan, audit, runtime)
            try:
                reference = None
                for mode in modes:
                    worker.complete(audio, 'B5', 'warmup', export_mode=mode)
                    row = worker.complete(audio, 'B5', 'measure', export_mode=mode)
                    task = Path(row['task'])
                    export = json.loads((task/'full-export.json').read_text())
                    if export['handoff'] != mode or export['reused_frames'] != row['frames']:
                        raise ValueError('Full export mode or cropped frame count differs from request')
                    if reference is not None and signature(row) != reference:
                        raise ValueError('Serial and post-publication media bytes differ')
                    reference = signature(row)
                    dest = output/(mode+'.mp4')
                    dest.hardlink_to(row['video'])
                    result['requests'].append(dict(mode=mode, video=dest.name, task=str(task),
                        frames=row['frames'], full_sha256=row['full_sha256'], chunk_sha256=row['chunk_sha256'],
                        first_segment_seconds=row['first_readable_seconds'],
                        full_file_seconds=export['file_readable'] - row['requested_at']))
                    write(output/'result.json', result)
            finally:
                worker.close()
        result['status'] = 'completed'
    except BaseException as exc:
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write(output/'result.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='examples/input.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--student', action='store_true', help='Use locally verified FFN-12288 student 830345')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--export', choices=('serial', 'published'), default='published')
    modes.add_argument('--compare', action='store_true', help='Check both modes on one worker with identical weights and input')
    parser.add_argument('--runtime-dir', type=Path, default=Path('/tmp'))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    run(args)
    print(args.output/('plan.json' if args.dry_run else 'result.json'))


if __name__ == '__main__':
    main()

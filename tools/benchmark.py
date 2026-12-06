"""Same-worker B0/B5 and leave-one-out benchmarks on a local dual-Hopper machine."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import wave

from scripts.baseline_comparison_config import configuration, sha, write
from scripts.baseline_comparison_worker import Worker
from scripts.baseline_comparison_analysis import SCALARS, paired_effect, pair_rows, strict_summary
from tools.run import ROOT, environment, prepare_case


def schedule(comparison, pairs):
    if pairs < 1:
        raise ValueError('pairs must be positive')
    control = 'B0' if comparison == 'M1' else 'B5-minus-'+comparison[3:]
    configuration(control)
    rows = []
    for pair in range(pairs):
        order = (control, 'B5') if pair % 4 in (0, 3) else ('B5', control)
        for position, variant in enumerate(order):
            rows.append(dict(comparison_id=comparison, pair_id=pair, position=position,
                             variant=variant, fixture='local'))
    return rows


def signature(row):
    return row['full_sha256'], row['chunk_sha256']


def check_correctness(rows):
    references = [r for r in rows if r['variant'] == 'B0' and r.get('state_audit')]
    if not references:
        raise ValueError('Missing B0 correctness reference')
    reference = references[0]
    ref_state = [json.loads((Path(reference['task'])/f'effective-config-rank-{rank}.json').read_text())
                 for rank in (0, 1)]
    for row in rows:
        if signature(row) != signature(reference):
            raise ValueError('Full video or chunk bytes differ from B0: '+row['name'])
        if row.get('state_audit'):
            for rank, expected in enumerate(ref_state):
                actual = json.loads((Path(row['task'])/f'effective-config-rank-{rank}.json').read_text())
                if len(actual.get('kv_sha256', {})) != 240 or len(actual.get('rng_sha256', [])) != 2:
                    raise ValueError('Incomplete KV/RNG audit')
                if any(actual[key] != expected[key] for key in ('kv_sha256', 'rng_sha256')):
                    raise ValueError('KV/RNG state differs from B0: '+row['name'])
    return reference


def audit_media(rows):
    # Byte identity proves all outputs equivalent; decode each distinct file once.
    from scripts.inference_opt_decode import decode
    reference = check_correctness(rows)
    decoded = [decode(reference['video'])] + [decode(p) for p in reference['chunk_paths']]
    if decoded[0]['frames'] != reference['frames'] or sum(r['frames'] for r in decoded[1:]) != reference['frames']:
        raise ValueError('Decoded frame count mismatch')
    return dict(status='passed', requests=len(rows), decoded_reference_files=len(decoded),
                all_full_and_chunk_bytes_identical=True, kv_rng_identical=True,
                reference_media=decoded)


def summarize(result, output):
    rows = result['rows']
    pairs, issues = pair_rows(rows, result['comparison'], 'local', result['pairs'])
    metrics = {metric: paired_effect(pairs, metric) for metric in SCALARS}
    strict = {label: strict_summary([pair[i] for pair in pairs])
              for i, label in enumerate(('control', 'B5'))}
    memory = []
    for rank in (0, 1):
        if pairs:
            memory.append(dict(rank=rank,
                control_peak_GiB=max(a['gpu_peak_allocated_bytes'][rank] for a,b in pairs)/2**30,
                B5_peak_GiB=max(b['gpu_peak_allocated_bytes'][rank] for a,b in pairs)/2**30))
    summary = dict(status=result['status'], planned_pairs=result['pairs'], complete_pairs=len(pairs),
        pairing_issues=issues, metrics=metrics, strict=strict, memory=memory,
        correctness=result.get('correctness', {'status':'not_run'}),
        sustained_realtime_accepted=False, browser_tested=False,
        note='Intervals are exploratory paired bootstrap intervals. Short local inputs do not establish sustained realtime.')
    write(output/'summary.json', summary)
    columns = ['name','variant','phase','pair_id','status'] + list(SCALARS)
    with (output/'requests.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    text = ['# 本机性能对照', '', f"状态：{result['status']}；完整配对：{len(pairs)}/{result['pairs']}。",
        '', 'B0 保留 FP8/cuDNN 等共同实现，仅关闭五项工程优化。所有延迟单位为 ms，改善为控制组减 B5。',
        '', '| 指标 | 控制组 p50 | B5 p50 | 配对平均改善 | 95% 探索性区间 |',
        '|---|---:|---:|---:|---|']
    for key, value in metrics.items():
        if value['evidence_status'] != 'complete' or key == 'rtf':
            continue
        ci = value['paired_mean_bootstrap95']
        text.append(f"| {key} | {value['baseline']['p50']*1000:.2f} | {value['candidate']['p50']*1000:.2f} | {value['paired_mean']*1000:.2f} | [{ci[0]*1000:.2f}, {ci[1]*1000:.2f}] |")
    text += ['', '## 严格区间与资源', '',
        '| 配置 | 严格 CPU FPS | CPU 区间 p95 (ms) | 可读区间 p95 (ms) |',
        '|---|---:|---:|---:|']
    for label, value in strict.items():
        if value['evidence_status'] == 'complete':
            text.append(f"| {label} | {value['cpu_fps']:.3f} | {value['cpu']['p95']*1000:.2f} | {value['encoded']['p95']*1000:.2f} |")
        else:
            text.append(f"| {label} | 证据不足 | — | — |")
    for value in memory:
        text.append(f"\nrank {value['rank']} 峰值 allocated：{value['control_peak_GiB']:.3f} → {value['B5_peak_GiB']:.3f} GiB。")
    text += ['', '逐轮数据、所有慢样本及区间排除原因保留在 result.json；失败记录见 worker-run/requests.jsonl。',
        '文件标记 20 FPS 不等于生成达到 20 FPS；短测不能替代长时持续实时或浏览器验收。']
    (output/'summary.md').write_text('\n'.join(text)+'\n')
    return summary


def verified_source(root):
    snapshot = json.loads((root/'source-snapshot.json').read_text())
    for name, expected in snapshot['runtime_sha256'].items():
        if sha(root/name) != expected:
            raise ValueError('Source differs from release snapshot: '+name)
    return snapshot['runtime_sha256']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='examples/input.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--comparison', choices=('M1', 'M2-O1', 'M2-O2', 'M2-O3', 'M2-O4', 'M2-O5'), default='M1')
    parser.add_argument('--pairs', type=int, help='Default: M1=8, M2=4; use 1 only for a smoke run')
    parser.add_argument('--runtime-dir', type=Path, default=Path('/tmp'), help='Existing node-local directory for FFmpeg copies')
    parser.add_argument('--dry-run', action='store_true', help='Prepare input and plan; do not load models or allocate GPUs')
    args = parser.parse_args()
    count = args.pairs if args.pairs is not None else (8 if args.comparison == 'M1' else 4)
    planned = schedule(args.comparison, count)
    output = args.output.resolve()
    prepared = prepare_case(args.input, output)
    template = json.loads(prepared.read_text())
    with wave.open(template[0]['audio']) as wav:
        audio = wav.readframes(wav.getnframes())
    common = dict(size='416*720', media_fps=20, steps=3, seed=42, fp8_gemm=True,
        attention='cuDNN', kv='BF16', vae='overlap', audio_lookahead=.5, audio_history=4,
        omp_num_threads=8, input_pcm_sha256=__import__('hashlib').sha256(audio).hexdigest(),
        reference_sha256=sha(template[0]['reference_image']))
    plan = dict(source_sha256=verified_source(ROOT), allow_n1=False, common=common)
    write(output/'plan.json', dict(plan, comparison=args.comparison, pairs=count, schedule=planned,
        dry_run=args.dry_run, preflight_variants=list(dict.fromkeys(['B0', planned[0]['variant'], 'B5'])),
        warmup='One unpaced, unmeasured request after each variant change', measured_input='100ms paced PCM with explicit EOS'))
    if args.dry_run:
        print(f'Plan ready: {output}/plan.json; no GPU work performed.')
        return
    from tools.models import verified_receipt
    from scripts.local_ffmpeg_runtime import stage
    audit = verified_receipt()
    env = environment()
    os.environ.update(env)
    for binary in ('ffmpeg', 'ffprobe', 'sox'):
        if not shutil.which(binary):
            raise FileNotFoundError(binary+' missing from PATH')
    result = dict(status='running', comparison=args.comparison, pairs=count, common=common, rows=[])
    write(output/'result.json', result)
    with tempfile.TemporaryDirectory(prefix='liveact-ffmpeg-', dir=args.runtime_dir.resolve()) as local:
        runtime = stage(shutil.which('ffmpeg'), local)
        write(output/'ffmpeg-runtime.json', runtime)
        versions = subprocess.check_output([os.sys.executable, '-m', 'pip', 'freeze'], text=True)
        (output/'pip-freeze.txt').write_text(versions)
        worker = None
        try:
            worker = Worker(ROOT, output/'worker-run', template, plan, audit, runtime)
            def complete(variant, phase, **identity):
                row = worker.complete(audio, variant, phase, **identity)
                row.update(allocation=str(output), source_version=sha(ROOT/'source-snapshot.json'))
                result['rows'].append(row)
                write(output/'result.json', result)
                return row
            for variant in dict.fromkeys(['B0', planned[0]['variant'], 'B5']):
                complete(variant, 'correctness', paced=False, state_audit=True, fixture='local')
            check_correctness(result['rows'])
            for item in planned:
                variant = item['variant']
                if worker.current_variant != variant:
                    complete(variant, 'warmup', paced=False, fixture='local')
                complete(variant, 'measure', **{k:v for k,v in item.items() if k != 'variant'})
            worker.close()
            worker = None
            # Decode after releasing GPUs, and only the distinct reference media.
            result['correctness'] = audit_media(result['rows'])
            result['status'] = 'completed'
        except BaseException as exc:
            result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            if worker is not None:
                worker.close()
            write(output/'result.json', result)
            summarize(result, output)
    print(f'Completed. Read {output}/summary.md')


if __name__ == '__main__':
    main()

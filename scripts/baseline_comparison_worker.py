"""Private worker/client and observed metrics for the five-factor experiment."""
import base64
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import time

from scripts.baseline_comparison_config import audit_effective, configuration, sha, write
from scripts.hopper_resident_transport import endpoint
from video_timing import required_blocks, target_frame_count


def request(root, action, *, timeout=25, **payload):
    host, port, token = endpoint(str(Path(root).resolve()))
    with socket.create_connection((host, port), timeout=timeout) as channel:
        channel.settimeout(timeout)
        channel.sendall((json.dumps(dict(action=action, token=token, **payload)) + '\n').encode())
        with channel.makefile('rb') as reader:
            data = reader.readline((1 << 20) + 1)
    if len(data) > 1 << 20 or not data.endswith(b'\n'):
        raise ValueError('Oversized or incomplete experiment response')
    result = json.loads(data)
    if not result['ok']:
        raise RuntimeError(result['error'])
    return result['result']


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def output_intervals(chunks, outputs, completions, features, eos_at):
    """Record every interval and every exclusion, including the release-driving block."""
    intervals=[]
    for i in range(1,len(chunks)):
        reasons=[]
        if i==1:reasons.append('first_to_second')
        if any(chunks[j]['frames']!=32 for j in (i-1,i)):reasons.append('not_two_full_blocks')
        if i==len(chunks)-1:reasons.append('last_output')
        if any(completions[r][j]['source_eof'] or features[r][j]['source_eof_received']
               for r in (0,1) for j in (i-1,i)):
            reasons.append('source_eos_at_endpoint_or_release')
        if any(chunks[j]['readable_at']>=eos_at or any(o[j]['completed_at']>=eos_at for o in outputs)
               for j in (i-1,i)):
            reasons.append('output_after_wall_eos')
        intervals.append(dict(block=i,reasons=reasons,
            cpu=max(o[i]['completed_at']-o[i-1]['completed_at'] for o in outputs),
            rank0_cpu=outputs[0][i]['completed_at']-outputs[0][i-1]['completed_at'],
            encoded=chunks[i]['readable_at']-chunks[i-1]['readable_at']))
    return intervals


def measured_metrics(task, control, origin, terminal):
    """Keep all output intervals; strict exclusions use both endpoints and driving blocks."""
    task = Path(task)
    state = json.loads((task / 'turn.json').read_text())
    records = [json.loads((task / f'effective-config-rank-{rank}.json').read_text()) for rank in (0, 1)]
    cfg = configuration(control['variant'], allow_n1=True)
    audit_effective(cfg, records, require_hit=control['phase'] == 'measure' and cfg.replay)
    ranks = [json.loads((task / f'resident-task-rank-{rank}.json').read_text()) for rank in (0, 1)]
    traces = [json.loads((task / f'p0-rank-{rank}.json').read_text()) for rank in (0, 1)]
    chunks = lines(task / 'chunks.jsonl')
    features = [lines(next(task.glob(f'streaming-audio-*-rank-{rank}.jsonl'))) for rank in (0, 1)]
    frames = target_frame_count(state['audio']['received_samples'] / 16000, 20)
    if len(chunks) != required_blocks(frames) or sum(c['frames'] for c in chunks) != frames:
        raise ValueError('Incorrect frame/chunk count')
    if state['audio']['pending_samples'] or state['audio']['capacity_samples'] != 204800:
        raise ValueError('Input not drained or queue capacity changed')
    for rank in ranks:
        p = rank['pipeline']
        if rank['cleared_kv_tensors'] != 240 or rank['model_loads'] != 1 or p['pending']:
            raise ValueError('Model/KV/output state contract failed')
        if p['backend']['collective_blocks'] != list(range(len(chunks))) or p['backend']['worker_issues_collectives']:
            raise ValueError('VAE collective order/owner changed')
        if rank['input_samples_consumed'] != state['audio']['received_samples'] or not rank['input_eos_seen']:
            raise ValueError('Consumed PCM/EOS mismatch')
    sender = json.loads((task / 'sender.json').read_text())
    if sender['paced'] and any(x['sent_at'] < x['target'] - 1e-6 for x in sender['packets']):
        raise ValueError('Sender used future PCM')
    if control['phase'] == 'measure' and any(t['gpu_events'] or t['diagnostic_cuda_events'] for t in traces):
        raise ValueError('Diagnostic instrumentation in performance run')
    for i, c in enumerate(chunks):
        if c['block'] != i or (i and c['start_pts'] != chunks[i-1]['end_pts']):
            raise ValueError('Output order/PTS mismatch')
        if abs(c['end_pts']-c['start_pts']-c['frames']/20) > 1e-7:
            raise ValueError('Wrong media duration')
        with Path(c['path']).open('rb') as stream:
            if len(stream.read(16)) != 16:
                raise ValueError('Advertised chunk not readable')
    outputs = [r['pipeline']['outputs'] for r in ranks]
    intervals = output_intervals(chunks,outputs,[r['completions'] for r in records],features,state['eos_at'])
    strict = [x for x in intervals if not x['reasons']]
    first = chunks[0]['readable_at']
    start = max(c['readable_at']-c['start_pts'] for c in chunks)
    arrivals = json.loads((task / 'p0-arrivals.json').read_text())
    necessary = min(next((x['at'] for x in arrivals if x['samples'] >= 26400), state['eos_at']), state['eos_at'])
    videos = list(task.glob('*_audio-3-mono16k.mp4'))
    if len(videos) != 1:
        raise ValueError('Expected one full video')
    encodes = records[0]['encoder']['encodes']
    blocks = [dict(block=i, start_pts=c['start_pts'], frames=c['frames'],
        readable=c['readable_at']-origin, deficit=c['readable_at']-first-c['start_pts'],
        cpu=[o[i]['completed_at']-origin for o in outputs],
        completion=[r['completions'][i] for r in records]) for i, c in enumerate(chunks)]
    result = dict(control, name=task.name, status='completed', requested_at=origin, terminal_at=terminal,
        task=str(task), frames=frames, paced=sender['paced'], effective_config_verified=True,
        first_readable_seconds=first-origin,
        first_to_second_seconds=chunks[1]['readable_at']-first if len(chunks)>1 else None,
        first_full_cpu_seconds=max(o[1]['completed_at'] for o in outputs)-origin if len(chunks)>1 else None,
        first_full_readable_seconds=chunks[1]['readable_at']-origin if len(chunks)>1 else None,
        necessary_audio_to_first_readable=first-necessary,
        extra_start_buffer_seconds=max(0, start-first),
        earliest_recorded_continuous_start_seconds=start-origin,
        end_to_end_seconds=terminal-origin, rtf=(terminal-origin)/(frames/20),
        eos_to_terminal_seconds=terminal-state['eos_at'],
        eos_to_last_readable_seconds=chunks[-1]['readable_at']-state['eos_at'],
        strict_cpu_intervals=[x['cpu'] for x in strict],
        strict_rank0_cpu_intervals=[x['rank0_cpu'] for x in strict],
        strict_encoded_intervals=[x['encoded'] for x in strict],
        intervals=intervals, blocks=blocks, pixel_preparation_seconds=statistics.mean(x['rgb_seconds'] for x in encodes),
        cpu_to_readable_seconds=statistics.mean(x['cpu_to_encoded_seconds'] for x in encodes),
        ffmpeg_communicate_median_seconds=statistics.median(e['seconds'] for e in traces[0]['events'] if e['stage']=='ffmpeg_communicate'),
        gpu_peak_allocated_bytes=[r['pipeline']['backend']['peak_allocated_bytes'] for r in ranks],
        gpu_peak_reserved_bytes=[r['pipeline']['backend']['peak_reserved_bytes'] for r in ranks],
        gpu_allocated_end_bytes=[r['gpu_allocated_bytes'] for r in ranks],
        gpu_reserved_end_bytes=[r['gpu_reserved_bytes'] for r in ranks],
        host_memory=[t['host_memory'] for t in traces],
        replay=[r['replay'] for r in records], input_queue_peak_samples=state['audio']['peak_pending_samples'],
        output_queue_peak=ranks[0]['output_queue_peak'], video=str(videos[0]),
        full_sha256=sha(videos[0]), chunk_paths=[c['path'] for c in chunks],
        chunk_sha256=[sha(c['path']) for c in chunks])
    return result


class Worker:
    def __init__(self, root, output, template, plan, audit, runtime, *, duration=15, legacy=False):
        self.root, self.output = Path(root), Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.worker = self.output / 'worker'
        self.worker.mkdir()
        self.process = None
        self.counter = 0
        self.current_variant = None
        self.plan = plan
        self.duration = duration
        self.legacy = legacy
        self.log = None
        write(self.worker / 'template.json', template)
        receipt = dict(root=str(self.root), model=str(self.root/'models/LiveAct'),
                       source_sha256=plan['source_sha256'], model_audit=audit,
                       duration_limit=duration, ffmpeg_runtime=runtime, allow_n1=plan.get('allow_n1', False))
        receipt['common']=plan['common']
        if 'short_speech' in plan:
            receipt['short_speech'] = plan['short_speech']
        write(self.output / 'receipt.json', receipt)
        # Drop unrelated inherited experimental switches; select shared compute explicitly.
        env = {k:v for k,v in os.environ.items() if not k.startswith('LIVEACT_')}
        env.update(LIVEACT_HPC3_ROOT=str(self.root), LIVEACT_HOPPER_NORM_MODE='all',
                   LIVEACT_HOPPER_VAE_MODE='overlap', LIVEACT_H6_ROOT=str(self.worker),
                   LIVEACT_H6_TEMPLATE=str(self.worker/'template.json'),
                   LIVEACT_COMPARISON_RECEIPT=str(self.output/'receipt.json'))
        entry = 'scripts.hopper_baseline_comparison'
        if legacy:
            raise ValueError('Use B0 for the portable comparison baseline')
        command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc_per_node=2',
            '-m', entry, '--ckpt_dir', str(self.root/'models/LiveAct'), '--wav2vec_dir', str(self.root/'models/chinese-wav2vec2-base'),
            '--input_json', str(self.worker/'template.json'), '--size', '416*720', '--fps', '20', '--seed', '42',
            '--t5_cpu', '--dura_print', '--no-cudnn-benchmark', '--audio_stream_pcm', '--audio_lookahead', '0.5',
            '--audio_history', '4', '--fp8_gemm']
        write(self.output/'command.json', dict(argv=command, environment={k:v for k,v in env.items() if k.startswith(('LIVEACT_', 'OMP_', 'NCCL_', 'TORCH_', 'USE_'))}))
        self.log = (self.output/'generation.log').open('w')
        started = time.monotonic()
        self.process = subprocess.Popen(command, cwd=self.worker, env=env, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            self.wait(lambda: self.ready(), 720)
        except BaseException:
            self.close()
            raise
        write(self.output/'load.json', dict(seconds=time.monotonic()-started))

    def ready(self):
        try:
            return json.loads((self.worker/'service.json').read_text())['status'] == 'ready'
        except (FileNotFoundError, json.JSONDecodeError):
            return False

    def wait(self, function, timeout):
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError('Resident worker exited; inspect generation.log')
            value = function()
            if value:
                return value
            time.sleep(.02)
        raise TimeoutError('Resident transition deadline exceeded')

    def begin(self, variant, phase, *, state_audit=False, probe=False, **identity):
        if request(self.worker, 'status')['current_turn'] is not None:
            raise ValueError('Configuration switch requires idle worker')
        self.counter += 1
        name = f'request-{self.counter:04d}'
        if self.legacy:
            name = 'candidate-' + name
        control = dict(identity, turn_id=name, variant=variant, phase=phase, state_audit=state_audit, probe=probe)
        validate = configuration(variant, allow_n1=self.plan.get('allow_n1', False))
        write(self.worker/'comparison-control.json', control)
        self.current_variant = validate.name
        origin = time.monotonic()
        request(self.worker, 'start', turn_id=name)
        return name, control, origin

    def send(self, name, audio, *, paced, eos=True):
        start = time.monotonic()
        packets = []
        for sequence, offset in enumerate(range(0, len(audio), 3200)):
            packet = audio[offset:offset+3200]
            target = start+(offset+len(packet))/32000
            delay = target-time.monotonic()
            if paced and delay > 0:
                time.sleep(delay)
            at = time.monotonic()
            request(self.worker, 'pcm', turn_id=name, sequence=sequence, pcm=base64.b64encode(packet).decode())
            packets.append(dict(sequence=sequence, target=target, sent_at=at, ack_at=time.monotonic(), samples=len(packet)//2))
        if eos:
            request(self.worker, 'eos', turn_id=name)
        write(self.worker/'tasks'/name/'sender.json', dict(paced=paced, started_at=start, packets=packets))

    def terminal(self, name, *, wanted='completed'):
        def done():
            s = request(self.worker, 'status', turn_id=name)
            if s['status'] not in ('completed', 'cancelled') or not isinstance(s.get('render'), dict):
                return None
            if s['status'] != wanted or s['render']['status'] != wanted:
                raise ValueError('Unexpected request terminal status')
            task = self.worker/'tasks'/name
            files = [task/f'p0-rank-{r}.json' for r in (0, 1)]
            if not self.legacy:
                files += [task/f'effective-config-rank-{r}.json' for r in (0, 1)]
            if not all(p.exists() for p in files) or request(self.worker, 'status')['current_turn'] is not None:
                return None
            return s
        return self.wait(done, max(300, self.duration+300))

    def complete(self, audio, variant, phase, *, paced=True, state_audit=False, probe=False, **identity):
        name, control, origin = self.begin(variant, phase, state_audit=state_audit, probe=probe, **identity)
        record = dict(control, name=name, requested_at=origin, worker=str(self.output), status='started')
        path = self.output/'requests.jsonl'
        with path.open('a') as stream:
            stream.write(json.dumps(record)+'\n')
        try:
            self.send(name, audio, paced=paced)
            state = self.terminal(name)
            terminal = time.monotonic()
            task = self.worker/'tasks'/name
            if self.legacy:
                videos = list(task.glob('*_audio-3-mono16k.mp4'))
                if len(videos) != 1:
                    raise ValueError('Legacy full output missing')
                row = dict(control, name=name, status='completed', task=str(task), video=str(videos[0]),
                           frames=sum(c['frames'] for c in state['chunks']),
                           chunk_paths=[c['path'] for c in state['chunks']], worker=str(self.output))
            else:
                row = measured_metrics(task, control, origin, terminal)
                row['worker'] = str(self.output)
            write(task/'measurement.json', row)
            with path.open('a') as stream:
                stream.write(json.dumps(dict(record, status='completed'))+'\n')
            print(json.dumps({k:row.get(k) for k in ('name','variant','phase','fixture','first_readable_seconds')}), flush=True)
            return row
        except BaseException as exc:
            with path.open('a') as stream:
                stream.write(json.dumps(dict(record, status='failed', error=f'{type(exc).__name__}: {exc}'))+'\n')
            raise

    def interrupt(self, audio, variant, kind, fixture):
        name, control, origin = self.begin(variant, 'recovery-check', fixture=fixture, kind=kind)
        self.send(name, audio[:2*32000], paced=True, eos=False)
        at = time.monotonic()
        if kind == 'cancel':
            request(self.worker, 'cancel', turn_id=name)
        ack = time.monotonic()-at
        state = self.terminal(name, wanted='cancelled')
        if state['chunks'] or state['audio']['pending_samples']:
            raise ValueError('Cancelled output/input not hidden/drained')
        row = dict(control, status='cancelled', name=name, ack_seconds=ack if kind=='cancel' else None,
                   cleanup_seconds=time.monotonic()-at, total_seconds=time.monotonic()-origin,
                   task=str(self.worker/'tasks'/name))
        write(self.worker/'tasks'/name/'interrupt-audit.json', row)
        return row

    def close(self):
        if self.process is not None and self.process.poll() is None:
            try:
                request(self.worker, 'shutdown', timeout=3)
                self.process.wait(timeout=40)
            except Exception:
                os.killpg(self.process.pid, signal.SIGTERM)
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait()
        if self.log:
            self.log.close()

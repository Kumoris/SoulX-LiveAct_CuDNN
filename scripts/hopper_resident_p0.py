"""Opt-in low-overhead host trace over the validated first-step renderer.

No CUDA synchronization is added. Host launch durations are not GPU durations.
The original inference/output implementations and their evidence gates stay intact.
"""
from contextlib import contextmanager
import functools
import inspect
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import types

from scripts import hopper_resident_generate as resident
from scripts import hopper_resident_first_step as replay_entry
from scripts import hopper_resident_encoder as encoder

ACTIVE = [None]


class Trace:
    def __init__(self, runtime):
        self.turn_id = runtime.turn['id']
        self.rank = runtime.rank
        self.block = -1
        self.events = []
        self.lock = threading.Lock()
        self.gpu_diagnostic = self.turn_id.startswith('diag-')
        self.gpu_events = []

    def add(self, stage, start, end, *, block=None, **details):
        with self.lock:
            if len(self.events) >= 4096:
                raise BufferError('P0 trace exceeded the 15-second turn bound')
            self.events.append(dict(turn_id=self.turn_id, rank=self.rank,
                block=self.block if block is None else block, stage=stage,
                start=start, end=end, seconds=end-start, **details))

    @contextmanager
    def span(self, stage, **details):
        start = time.monotonic()
        try:
            yield
        finally:
            self.add(stage, start, time.monotonic(), **details)


def timed(stage, function, *args, **kwargs):
    trace = ACTIVE[0]
    if trace is None:
        return function(*args, **kwargs)
    with trace.span(stage):
        if trace.gpu_diagnostic and trace.block == 2 and stage == 'dit_host_forward':
            return cuda_timed(stage, trace.block, function, *args, **kwargs)
        return function(*args, **kwargs)


def cuda_timed(stage, block, function, *args, **kwargs):
    # Separate diagnostic turns only. Events are resolved after the existing
    # turn completion waits, never by synchronizing individual model blocks.
    import torch
    trace = ACTIVE[0]
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    try:
        return function(*args, **kwargs)
    finally:
        end.record()
        trace.gpu_events.append((stage, block, start, end))


# Observe CPython's unchanged communicate implementation, including its exact
# pipe write loop. Do not replace buffering, polling, timeout or error handling.
_PIPE_LOCAL = threading.local()
class _ObservedOS:
    def __getattr__(self, name):
        return getattr(os, name)

    def write(self, fd, data):
        process = getattr(_PIPE_LOCAL, 'process', None)
        start = time.monotonic()
        result = os.write(fd, data)
        if process is not None and fd == process.stdin.fileno():
            end = time.monotonic()
            if process.p0_pipe['first_write_at'] is None:
                process.p0_pipe['first_write_at'] = start
            process.p0_pipe['last_write_at'] = end
            process.p0_pipe['write_call_seconds'] += end-start
            process.p0_pipe['written_bytes'] += result
        return result


class TimedPopen(subprocess.Popen):
    _base = subprocess.Popen._communicate
    _namespace = dict(_base.__globals__, os=_ObservedOS())
    _observed = types.FunctionType(_base.__code__, _namespace,
                                  _base.__name__, _base.__defaults__, _base.__closure__)

    def communicate(self, *args, **kwargs):
        self.p0_pipe = dict(first_write_at=None, last_write_at=None,
                           write_call_seconds=0., written_bytes=0)
        _PIPE_LOCAL.process = self
        start = time.monotonic()
        try:
            return super().communicate(*args, **kwargs)
        finally:
            _PIPE_LOCAL.process = None
            if ACTIVE[0] is not None:
                ACTIVE[0].add('ffmpeg_communicate', start, time.monotonic(),
                    block=getattr(_PIPE_LOCAL, 'block', -1), **self.p0_pipe)

    def _communicate(self, *args, **kwargs):
        return self._observed(*args, **kwargs)


def traced_encoder_run():
    """Only add clocks to the accepted encoder; run the same pipe implementation."""
    import ast
    import textwrap
    tree = ast.parse(textwrap.dedent(inspect.getsource(encoder.EncoderWriter.run)))
    counts = {'row': 0, 'append': 0, 'publish': 0, 'popen': 0}
    class Insert(ast.NodeTransformer):
        def visit_Assign(self, node):
            if ast.unparse(node) == '(row, pixels) = item':
                counts['row'] += 1
                return [node, ast.parse("_PIPE_LOCAL.block = row['block']").body[0]]
            return self.generic_visit(node)
        def visit_Expr(self, node):
            if ast.unparse(node).startswith('self.turn.chunks.append(result)'):
                counts['append'] += 1
                return [ast.parse("published_start = time.monotonic()").body[0], node]
            return self.generic_visit(node)
        def visit_With(self, node):
            node = self.generic_visit(node)
            if "chunks.jsonl" in ast.unparse(node.items[0].context_expr):
                counts['publish'] += 1
                return [node, ast.parse("if ACTIVE[0] is not None:\n    ACTIVE[0].add('file_publication', published_start, time.monotonic(), block=row['block'], readable_at=encoded)").body[0]]
            return node
        def visit_Attribute(self, node):
            if ast.unparse(node) == 'subprocess.Popen':
                counts['popen'] += 1
                return ast.copy_location(ast.Name(id='TimedPopen', ctx=ast.Load()), node)
            return self.generic_visit(node)
    tree = ast.fix_missing_locations(Insert().visit(tree))
    if counts != dict(row=1, append=1, publish=1, popen=1):
        raise ValueError('Accepted encoder trace boundaries changed: '+str(counts))
    namespace = dict(encoder.__dict__, ACTIVE=ACTIVE, TimedPopen=TimedPopen, _PIPE_LOCAL=_PIPE_LOCAL)
    exec(compile(tree, inspect.getsourcefile(encoder.EncoderWriter), 'exec'), namespace)
    return namespace['run']


def traced_vae_finish(original):
    """Time existing waits and copies; never insert a new stream wait."""
    import ast
    import textwrap
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    stages = {
        'partial = job.result(timeout=self.timeout)': 'vae_future_wait',
        'self.compute_stream.synchronize()': 'dit_dependency_wait',
        "output = self.join(self.vae, partial['chunk'], *partial['grid'])": 'vae_join_gather_wait',
        "pinned = torch.empty(output.shape, dtype=output.dtype, device='cpu', pin_memory=True)": 'pinned_allocation',
        'pinned.copy_(output, non_blocking=True)': 'd2h_enqueue',
        'copied.synchronize()': 'd2h_completion_wait',
    }
    counts = dict.fromkeys(stages, 0)
    class Insert(ast.NodeTransformer):
        def observe(self, node):
            key = ast.unparse(node)
            if key not in stages: return self.generic_visit(node)
            counts[key] += 1
            wrapper = ast.parse("with ACTIVE[0].span("+repr(stages[key])+", block=getattr(job, 'p0_block', None)):\n    pass").body[0]
            wrapper.body = [node]
            return ast.copy_location(wrapper, node)
        visit_Assign = observe
        visit_Expr = observe
    tree = ast.fix_missing_locations(Insert().visit(tree))
    if any(n != 1 for n in counts.values()):
        raise ValueError('VAE timing boundaries changed: '+str(counts))
    namespace = dict(original.__globals__, ACTIVE=ACTIVE)
    exec(compile(tree, inspect.getsourcefile(original), 'exec'), namespace)
    return namespace['finish']


def host_memory():
    fields = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines() if ':' in line)
    return {key: int(fields[key].strip().split()[0])*1024 for key in ('VmRSS', 'VmHWM')}


def main():
    # Selection is private and opt-in; baseline always uses all latest features.
    if os.environ.get('LIVEACT_P0_MODE', 'baseline') not in ('baseline', 'compare'):
        raise ValueError('Unknown P0 mode')
    from scripts import hopper_resident_transport as transport
    from src.audio_analysis.open_pcm import OpenPCMQueue, OpenPreparedPCM
    from src.audio_analysis.streaming_pcm import StreamingTempoPCM
    from src.audio_analysis.streaming_audio import StreamingAudioConditioner
    patches = []
    def patch(cls, name, function):
        patches.append((cls, name, getattr(cls, name)))
        setattr(cls, name, function)
    def wrap(cls, name, stage):
        original = getattr(cls, name)
        @functools.wraps(original)
        def call(*args, **kwargs):
            return timed(stage, original, *args, **kwargs)
        patch(cls, name, call)
    original_start = resident.Runtime.start
    installed = [False]
    initial_threads = [None]
    stream_pool = [None]
    def start(runtime, *args, **kwargs):
        ACTIVE[0] = trace = Trace(runtime)
        torch = runtime.generator.torch
        if initial_threads[0] is None: initial_threads[0] = torch.get_num_threads()
        candidate = os.environ.get('LIVEACT_P0_MODE') == 'compare' and runtime.turn['id'].startswith('candidate-')
        kind = os.environ.get('LIVEACT_P0_CANDIDATE', 'cpu2') if candidate else 'baseline'
        if kind not in ('baseline', 'cpu2', 'streams', 'pcm100'):
            raise ValueError('Unknown isolated P0 candidate')
        trace.candidate = kind
        threads = 2 if kind == 'cpu2' else initial_threads[0]
        # Turn-boundary setting; all previous output workers/collectives have
        # finished. Tensor operations, codec options and GPU streams are unchanged.
        if torch.get_num_threads() != threads:
            with trace.span('cpu_thread_pool_switch'):
                torch.set_num_threads(threads)
        result = timed('turn_reset_and_writer', original_start, runtime, *args, **kwargs)
        if not installed[0]:
            from model_liveact.bounded_video_pipeline import BoundedVideoPipeline
            from model_liveact.vae_overlap import CUDAOverlapBackend
            from model_liveact.model_memory_sp import WanModel
            from model_liveact.resident_stream_pool import StreamPool, pooled_initializer
            stream_pool[0] = StreamPool(torch.cuda.Stream)
            def stream(role, rank):
                return stream_pool[0].get(role, rank, reuse=ACTIVE[0].candidate=='streams')
            patch(CUDAOverlapBackend, '__init__', pooled_initializer(CUDAOverlapBackend.__init__, stream))
            original_trim = torch.cuda.empty_cache
            def trim():
                active = ACTIVE[0]
                if active is None: return original_trim()
                reserved = torch.cuda.memory_reserved()
                # Skip only the redundant turn-boundary trim, with a high-water
                # fallback. Model loading and baseline retain original behavior.
                if active.candidate == 'streams' and reserved < 70*2**30:
                    active.add('cuda_allocator_trim_skipped', time.monotonic(), time.monotonic(),
                        reserved_bytes=reserved, high_water_bytes=70*2**30)
                    return None
                with active.span('cuda_allocator_trim', reserved_bytes=reserved):
                    return original_trim()
            patch(torch.cuda, 'empty_cache', trim)
            original_begin = BoundedVideoPipeline.begin_block
            def begin(pipeline, block):
                ACTIVE[0].block = block
                return original_begin(pipeline, block)
            patch(BoundedVideoPipeline, 'begin_block', begin)
            wrap(WanModel, 'forward', 'dit_host_forward')
            original_local = CUDAOverlapBackend._local_work
            def local(backend, block, *args, **kwargs):
                with ACTIVE[0].span('vae_host_local', block=block):
                    # Local decode changes CUDA stream internally, so the
                    # host-only trace remains the authoritative span here.
                    return original_local(backend, block, *args, **kwargs)
            patch(CUDAOverlapBackend, '_local_work', local)
            original_submit = CUDAOverlapBackend.submit
            def submit(backend, block, *args, **kwargs):
                with ACTIVE[0].span('vae_submit', block=block):
                    job = original_submit(backend, block, *args, **kwargs)
                if not isinstance(job, dict): job.p0_block = block
                return job
            patch(CUDAOverlapBackend, 'submit', submit)
            patch(CUDAOverlapBackend, 'finish', traced_vae_finish(CUDAOverlapBackend.finish))
            observed_finish = CUDAOverlapBackend.finish
            def finish_output(backend, job):
                with ACTIVE[0].span('vae_wait_gather_d2h', block=getattr(job, 'p0_block', None)):
                    return observed_finish(backend, job)
            patch(CUDAOverlapBackend, 'finish', finish_output)
            # NCCL event timings are intentionally disabled in performance turns.
            for collective_name in ('all_to_all_single', 'all_gather', 'all_reduce'):
                original_collective = getattr(runtime.generator.dist, collective_name)
                def collective(*args, _original=original_collective, _name=collective_name, **kwargs):
                    active = ACTIVE[0]
                    if active is not None and active.gpu_diagnostic and active.block == 2:
                        values = [x for a in args for x in (a if isinstance(a, (list,tuple)) else [a])]
                        if any(getattr(value, 'is_cuda', False) for value in values):
                            return cuda_timed('collective_'+_name, active.block, _original, *args, **kwargs)
                    return _original(*args, **kwargs)
                patch(runtime.generator.dist, collective_name, collective)
            installed[0] = True
        trace.add('runtime_configuration', time.monotonic(), time.monotonic(),
            torch_threads=runtime.generator.torch.get_num_threads(),
            cpu_affinity=sorted(os.sched_getaffinity(0)))
        return result
    patch(resident.Runtime, 'start', start)
    for cls, name, stage in (
        (resident.Runtime, 'cached', 'fixed_conditions'),
        (resident.Runtime, 'broadcast', 'gloo_control_or_audio'),
        (resident.Runtime, 'publish', 'output_queue_offer'),
        (OpenPCMQueue, 'read_packet', 'pcm_packet_wait'),
        (OpenPreparedPCM, 'window', 'pcm_window'),
        (StreamingTempoPCM, 'push', 'sox_push'),
        (StreamingTempoPCM, 'read_available', 'sox_drain_wait'),
        (StreamingTempoPCM, 'finish', 'sox_eos'),
        (StreamingAudioConditioner, '__call__', 'audio_condition')):
        wrap(cls, name, stage)
    original_turn_init = transport.Turn.__init__
    def turn_init(turn, root, identifier, template, timeout):
        original_turn_init(turn, root, identifier, template, timeout)
        if (os.environ.get('LIVEACT_P0_MODE') == 'compare' and identifier.startswith('candidate-')
                and os.environ.get('LIVEACT_P0_CANDIDATE') == 'pcm100'):
            from src.audio_analysis.pcm_packet_granularity import read_100ms
            turn.queue.p0_packet_samples = 1600
            turn.queue.read_packet = lambda: timed('pcm_packet_wait', read_100ms, turn.queue)
    patch(transport.Turn, '__init__', turn_init)
    original_window = OpenPreparedPCM.window
    def prepared_window(source, *args, **kwargs):
        window, pcm, metadata = original_window(source, *args, **kwargs)
        metadata['packet_samples'] = getattr(source.source, 'p0_packet_samples', 3200)
        return window, pcm, metadata
    patch(OpenPreparedPCM, 'window', prepared_window)
    original_push = transport.Turn.push
    def push(turn, sequence, packet):
        arrived = time.monotonic()
        result = original_push(turn, sequence, packet)
        # Store arrival evidence with its own turn (never attach pending input
        # to an unrelated active trace). Bounded to <=150 regular packets.
        if not hasattr(turn, 'p0_arrivals'):
            turn.p0_arrivals = []
        turn.p0_arrivals.append(dict(sequence=sequence, at=arrived,
            accepted_at=time.monotonic(), samples=turn.queue.received))
        if len(turn.p0_arrivals) > 15000:
            raise BufferError('Arrival evidence exceeded per-turn sample bound')
        return result
    patch(transport.Turn, 'push', push)
    original_finish = resident.Runtime.finish
    def finish(runtime, *args, **kwargs):
        trace = ACTIVE[0]
        directory = Path(runtime.turn['directory'])
        try:
            return timed('turn_finish', original_finish, runtime, *args, **kwargs)
        finally:
            report = dict(turn_id=trace.turn_id, rank=trace.rank, events=trace.events,
                cuda_profiler=False, additional_cuda_synchronizations=0,
                diagnostic_cuda_events=trace.gpu_diagnostic,
                gpu_events=[dict(stage=stage,block=block,rank=trace.rank,turn_id=trace.turn_id,
                    milliseconds=start.elapsed_time(end) if end.query() else None)
                    for stage,block,start,end in trace.gpu_events],
                host_memory=host_memory(), stream_pool=stream_pool[0].report(), candidate=trace.candidate,
                scope='Host spans overlap; DiT/VAE host calls are not GPU kernel durations')
            (directory/f'p0-rank-{runtime.rank}.json').write_text(json.dumps(report)+'\n')
            ACTIVE[0] = None
    patch(resident.Runtime, 'finish', finish)
    original_commit = transport.Coordinator.finish_turn
    def commit(coordinator, report):
        turn = coordinator.current
        (turn.directory/'p0-arrivals.json').write_text(json.dumps(getattr(turn, 'p0_arrivals', []))+'\n')
        return original_commit(coordinator, report)
    patch(transport.Coordinator, 'finish_turn', commit)
    patch(encoder.EncoderWriter, 'run', traced_encoder_run())
    try:
        replay_entry.main()
    finally:
        for cls, name, original in reversed(patches):
            setattr(cls, name, original)


if __name__ == '__main__':
    main()

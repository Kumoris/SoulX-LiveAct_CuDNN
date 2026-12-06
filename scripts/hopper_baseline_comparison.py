"""Isolated seven-configuration resident entry. Model and production gates stay intact."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from scripts.baseline_comparison_config import configuration, validate_control, write


def configured_turn(original, *, allow_n1=False):
    def initialize(turn, root, identifier, template, timeout):
        control = json.loads((Path(root) / 'comparison-control.json').read_text())
        config = validate_control(control, identifier, allow_n1=allow_n1)
        original(turn, root, identifier, template, timeout)
        turn.data['_baseline_comparison'] = control
        turn.queue.p0_packet_samples = config.packet_samples
        if config.packet_samples == 1600:
            from src.audio_analysis.pcm_packet_granularity import read_100ms
            from scripts import hopper_resident_p0 as p0
            turn.queue.read_packet = lambda: p0.timed('pcm_packet_wait', read_100ms, turn.queue)
        write(turn.directory / 'requested-config.json', dict(control=control, config=config.record()))
    return initialize


def configure_replay(replay, cache, config, changed):
    if changed or not config.replay:
        replay.entry = None
    replay.begin(cache, enabled=config.replay)
    if not config.replay and replay.snapshot_bytes():
        raise ValueError('O2-off must release all replay state')


def verify_receipt(receipt):
    from tools.models import digest as file_sha, stat_identity
    root = Path(receipt['root'])
    if Path(receipt['model']).resolve() != (root / 'models/LiveAct').resolve():
        raise ValueError('Original full model required')
    for name, expected in receipt['source_sha256'].items():
        if file_sha(root / name) != expected:
            raise ValueError('Frozen source changed: ' + name)
    for name, identity in receipt['model_audit']['identities'].items():
        if stat_identity(root / name) != identity:
            raise ValueError('Model identity changed')


def main():
    receipt = json.loads(Path(os.environ['LIVEACT_COMPARISON_RECEIPT']).read_text())
    verify_receipt(receipt)
    from scripts import hopper_resident_p0 as p0, hopper_resident_transport as transport
    from scripts import hopper_runtime_cache
    from model_liveact.first_step_replay import FirstStepReplay
    from model_liveact.bounded_video_pipeline import BoundedVideoPipeline
    from model_liveact.denoise_output_boundary import finish_predecessor
    from model_liveact.critical_output_schedule import readiness_snapshot
    from src.audio_analysis.open_pcm import OpenPreparedPCM
    if receipt['duration_limit'] != 15:
        raise ValueError('The portable handoff supports 10–15 second inputs')
    # Do not enter the gap/tail drivers: they force pcm100 and O4 on.
    os.environ.update(LIVEACT_P0_MODE='baseline', LIVEACT_H6_LAYOUT='packed',
                      LIVEACT_H6_PUBLICATION_MODE='async')
    state = dict(variant=None, replay=None, active=None, commands=[])
    runtime_manifest = receipt['ffmpeg_runtime']
    # Validate each local runtime before the measured session, never during a turn.
    from scripts.baseline_comparison_config import sha
    for row in runtime_manifest['files']:
        if sha(row['source']) != row['sha256'] or sha(row['local']) != row['sha256']:
            raise ValueError('FFmpeg runtime identity changed')
    original_smoke = hopper_runtime_cache.pointwise_cache_smoke

    def initialized(rank, directory):
        result = original_smoke(rank, directory)
        from model_liveact.model_memory_sp import WanModel
        original_load = WanModel.from_pretrained
        def load(cls, path, *args, **kwargs):
            if Path(path).resolve() != Path(receipt['model']).resolve():
                raise ValueError('Wrong checkpoint')
            student = receipt.get('short_speech', {}).get('student', False)
            if student:
                from tools.models import STUDENT_MODEL
                path = Path(receipt['root'])/STUDENT_MODEL
                kwargs['use_safetensors'] = True
            model, info = original_load(path, *args, **kwargs, output_loading_info=True)
            if student and (len(model.blocks) != 40 or any(
                tuple(block.ffn[0].weight.shape) != (12288, 5120) or
                tuple(block.ffn[2].weight.shape) != (5120, 12288) for block in model.blocks
            )):
                raise ValueError('Unexpected FFN dimensions in the distilled student')
            allowed = {f'blocks.{i}.self_attn.te_dpa._extra_state' for i in range(40)}
            if info['missing_keys'] or info['mismatched_keys'] or info['error_msgs'] or set(info['unexpected_keys']) != allowed:
                raise ValueError('Strict checkpoint load failed: ' + str(info))
            write(Path(directory) / f'comparison-load-rank-{rank}.json', info)
            return model
        WanModel.from_pretrained = classmethod(load)
        return result

    original_command = p0.encoder.encoder_command
    original_popen = p0.TimedPopen
    class LocalPopen(original_popen):
        def __init__(self, args, *pos, **kwargs):
            if args[0] == runtime_manifest['binary']:
                kwargs['env'] = dict(kwargs.get('env') or os.environ,
                                     LD_LIBRARY_PATH=runtime_manifest['library_path'])
            super().__init__(args, *pos, **kwargs)

    def command(turn, row, shape, destination, *, bounded):
        cfg = configuration(turn.data['_baseline_comparison']['variant'], allow_n1=receipt['allow_n1'])
        if bounded != cfg.packed_pixels:
            raise ValueError('Filter/pixel selection mismatch')
        result = original_command(turn, row, shape, destination, bounded=bounded)
        result[0] = runtime_manifest['binary' if cfg.local_ffmpeg else 'source']
        state['commands'].append(dict(block=row['block'], binary=result[0], argv=result,
                                      local_runtime=cfg.local_ffmpeg, bounded_filters=bounded))
        return result

    original_timed = p0.timed
    def observe_ready(runtime, block, boundary):
        if state['control']['probe']:
            state['probes'].append(dict(block=block, boundary=boundary, at=time.monotonic(),
                source_eof=runtime.source.source_eof, **readiness_snapshot(runtime.pipeline)))

    def timed(stage, function, *args, **kwargs):
        result = original_timed(stage, function, *args, **kwargs)
        if stage == 'dit_host_forward' and state['active'] is not None:
            runtime, block, calls = state['active']
            calls += 1
            state['active'] = (runtime, block, calls)
            if block > 0:
                observe_ready(runtime, block, f'after-dit-{calls}')
                if calls == state['config'].drain_after_dit:
                    start = time.monotonic()
                    record = finish_predecessor(runtime.pipeline, block,
                        getattr(runtime.pipeline, 'comparison_outputs', []), enabled=True)
                    event = dict(dit_calls_completed=calls, source_eof=runtime.source.source_eof, **record)
                    state['drains'].append(event)
                    p0.ACTIVE[0].add('ready_output_boundary', start, time.monotonic(),
                                    policy='comparison_fixed_dit', **event)
        return result

    # Install after p0's instrumentation so replay keeps its historical wrapper order.
    def resident_entry():
        original_start = p0.resident.Runtime.start
        original_finish = p0.resident.Runtime.finish
        original_audio = p0.resident.Runtime.after_audio
        original_consume = BoundedVideoPipeline.consume
        original_complete = BoundedVideoPipeline._complete
        original_window = OpenPreparedPCM.window
        with ExitStack() as stack:
            def start(runtime, index, data, cache):
                control = data['_baseline_comparison']
                cfg = validate_control(control, runtime.turn['id'], allow_n1=receipt['allow_n1'])
                changed = state['variant'] != cfg.name
                # The previous request has fully drained before this hook is reached.
                if state['replay'] is not None and (changed or not cfg.replay):
                    state['replay'].entry = None
                os.environ['LIVEACT_H6_ENCODER'] = 'optimized' if cfg.packed_pixels else 'baseline'
                state.update(config=cfg, control=control, variant=cfg.name, cache=cache, active=None,
                             runtime=runtime, commands=[], drains=[], completions=[], probes=[], packets=[])
                result = original_start(runtime, index, data, cache)
                if state['replay'] is None:
                    from model_liveact.model_memory_sp import WanModel
                    torch, dist = runtime.generator.torch, runtime.generator.dist
                    def agree(value):
                        vote = torch.tensor(int(value), dtype=torch.int32)
                        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=runtime.group)
                        return bool(vote.item())
                    replay = FirstStepReplay(torch, agree)
                    state['replay'] = replay
                    original_forward = WanModel.forward
                    def forward(model, x, *args, **kwargs):
                        if args:
                            raise ValueError('Keyword conditioning required')
                        return replay.call(original_forward, model, x, **kwargs)
                    stack.enter_context(patch.object(WanModel, 'forward', forward))
                configure_replay(state['replay'], cache[0], cfg, changed)
                return result

            def after_audio(runtime, block):
                result = original_audio(runtime, block)
                state['active'] = (runtime, block, 0)
                observe_ready(runtime, block, 'after-audio')
                return result

            def consume(pipeline, block, latent, outputs):
                pipeline.comparison_outputs = outputs
                return original_consume(pipeline, block, latent, outputs)

            def complete(pipeline, outputs):
                output_block = pipeline.pending[0][0]
                started = time.monotonic()
                result = original_complete(pipeline, outputs)
                runtime = state['runtime']
                torch = runtime.generator.torch
                state['completions'].append(dict(output_block=output_block,
                    driving_block=p0.ACTIVE[0].block, source_eof=runtime.source.source_eof,
                    finish_started_at=started, cpu_complete=pipeline.completed[-1]['completed_at'],
                    allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                    host=p0.host_memory()))
                return result

            def window(source, *args, **kwargs):
                result = original_window(source, *args, **kwargs)
                # Rank0 observes the real reader; rank1 receives the same metadata.
                return result

            def finish(runtime, index):
                directory = Path(runtime.turn['directory'])
                replay = state['replay']
                writer = runtime.writer
                report = dict(rank=runtime.rank, config=state['config'].record(),
                    control=state['control'], replay=dict(replay.stats),
                    common=receipt.get('common'),torch_threads=runtime.generator.torch.get_num_threads(),
                    snapshot_resident_bytes=replay.snapshot_bytes(), runtime=runtime_manifest,
                    completions=state['completions'], drains=state['drains'], probes=state['probes'],
                    output_peak=runtime.pipeline.max_pending, additional_cuda_synchronizations=0)
                if state['control']['state_audit']:
                    torch = runtime.generator.torch
                    def digest(t):
                        raw = t.detach().contiguous().cpu().view(torch.uint8).numpy()
                        return hashlib.sha256(memoryview(raw)).hexdigest()
                    report['kv_sha256'] = {f'{step}/{layer}/{key}': digest(row[key])
                        for step, layers in state['cache'].items() for layer, row in layers.items()
                        for key in ('k', 'v')}
                    report['rng_sha256'] = [digest(torch.get_rng_state()), digest(torch.cuda.get_rng_state())]
                write(directory / f'first-step-rank-{runtime.rank}.json', replay.stats)
                result = original_finish(runtime, index)
                feature_paths = list(directory.glob(f'streaming-audio-*-rank-{runtime.rank}.jsonl'))
                features = [json.loads(line) for p in feature_paths for line in p.read_text().splitlines()]
                report['packet_samples'] = sorted({x['packet_samples'] for x in features})
                report['encoder'] = writer.report() if writer is not None else None
                report['encoder_commands'] = list(state['commands'])
                write(directory / f'effective-config-rank-{runtime.rank}.json', report)
                state['active'] = None
                return result

            stack.enter_context(patch.object(p0.resident.Runtime, 'start', start))
            stack.enter_context(patch.object(p0.resident.Runtime, 'finish', finish))
            stack.enter_context(patch.object(p0.resident.Runtime, 'after_audio', after_audio))
            stack.enter_context(patch.object(BoundedVideoPipeline, 'consume', consume))
            stack.enter_context(patch.object(BoundedVideoPipeline, '_complete', complete))
            stack.enter_context(patch.object(OpenPreparedPCM, 'window', window))
            p0.encoder.main()

    with ExitStack() as stack:
        stack.enter_context(patch.object(hopper_runtime_cache, 'pointwise_cache_smoke', initialized))
        stack.enter_context(patch.object(transport.Turn, '__init__', configured_turn(transport.Turn.__init__, allow_n1=receipt['allow_n1'])))
        stack.enter_context(patch.object(p0, 'TimedPopen', LocalPopen))
        stack.enter_context(patch.object(p0.encoder, 'encoder_command', command))
        stack.enter_context(patch.object(p0, 'timed', timed))
        stack.enter_context(patch.object(p0.replay_entry, 'main', resident_entry))
        if 'short_speech' in receipt:
            from scripts.short_speech import export_hooks
            stack.enter_context(export_hooks())
        p0.main()


if __name__ == '__main__':
    main()

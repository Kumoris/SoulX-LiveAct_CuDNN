"""Opt-in ready-output scheduling over the verified pcm100 resident baseline."""
import os
from pathlib import Path
import time

from scripts import hopper_resident_p0 as p0
from scripts import hopper_resident_transport as transport
from model_liveact.bounded_video_pipeline import BoundedVideoPipeline
from model_liveact.ready_output_drain import drain_ready
from src.audio_analysis.pcm_packet_granularity import read_100ms


def main():
    mode = os.environ.get('LIVEACT_GAP_DRAIN', 'off')
    if mode not in ('off', 'on', 'compare'):
        raise ValueError('Unknown ready-output mode')
    if os.environ.get('LIVEACT_P0_CANDIDATE') != 'pcm100':
        raise ValueError('This experiment requires pcm100 on both sides')
    original_init = transport.Turn.__init__
    original_consume = BoundedVideoPipeline.consume
    original_audio = p0.resident.Runtime.after_audio

    def initialize(turn, *args, **kwargs):
        original_init(turn, *args, **kwargs)
        # Both control and candidate use the independently verified 100 ms reader.
        turn.queue.p0_packet_samples = 1600
        turn.queue.read_packet = lambda: p0.timed('pcm_packet_wait', read_100ms, turn.queue)

    def consume(pipeline, block, latent, outputs):
        pipeline.gap_outputs = outputs
        return original_consume(pipeline, block, latent, outputs)

    def after_audio(runtime, block):
        result = original_audio(runtime, block)
        if mode == 'off':
            return result
        trace = p0.ACTIVE[0]
        enabled = mode == 'on' or runtime.turn['id'].startswith('candidate-')
        torch, dist = runtime.generator.torch, runtime.generator.dist
        def agree(value):
            start = time.monotonic()
            vote = torch.tensor(int(value), dtype=torch.int32)
            dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=runtime.group)
            trace.add('ready_output_vote', start, time.monotonic(), block=block)
            return bool(vote.item())
        start = time.monotonic()
        record = drain_ready(runtime.pipeline, block,
            getattr(runtime.pipeline, 'gap_outputs', []), enabled=enabled, agree=agree)
        trace.add('ready_output_boundary', start, time.monotonic(), **record)
        return result

    transport.Turn.__init__ = initialize
    BoundedVideoPipeline.consume = consume
    p0.resident.Runtime.after_audio = after_audio
    try:
        p0.main()
    finally:
        transport.Turn.__init__ = original_init
        BoundedVideoPipeline.consume = original_consume
        p0.resident.Runtime.after_audio = original_audio


if __name__ == '__main__':
    main()

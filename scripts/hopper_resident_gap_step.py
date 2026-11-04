"""Opt-in predecessor finish after two DiT calls; both modes use pcm100."""
import os
import time
from scripts import hopper_resident_p0 as p0
from scripts import hopper_resident_transport as transport
from model_liveact.bounded_video_pipeline import BoundedVideoPipeline
from model_liveact.denoise_output_boundary import finish_predecessor
from src.audio_analysis.pcm_packet_granularity import read_100ms


def main():
    mode=os.environ.get('LIVEACT_GAP_DRAIN','off')
    if mode not in ('off','on','compare'):raise ValueError('Unknown output boundary mode')
    if os.environ.get('LIVEACT_P0_CANDIDATE')!='pcm100':raise ValueError('pcm100 baseline required')
    original_init=transport.Turn.__init__;original_consume=BoundedVideoPipeline.consume
    original_audio=p0.resident.Runtime.after_audio;original_timed=p0.timed
    active=[None]
    def initialize(turn,*args,**kwargs):
        original_init(turn,*args,**kwargs)
        turn.queue.p0_packet_samples=1600
        turn.queue.read_packet=lambda:p0.timed('pcm_packet_wait',read_100ms,turn.queue)
    def consume(pipeline,block,latent,outputs):
        pipeline.gap_outputs=outputs
        return original_consume(pipeline,block,latent,outputs)
    def after_audio(runtime,block):
        result=original_audio(runtime,block)
        active[0]=(runtime,block,0)
        return result
    def timed(stage,function,*args,**kwargs):
        result=original_timed(stage,function,*args,**kwargs)
        if stage!='dit_host_forward' or active[0] is None or mode=='off':return result
        runtime,block,calls=active[0];calls+=1;active[0]=(runtime,block,calls)
        # Exactly the original VAE gather, at a common between-call boundary.
        # The first block has no predecessor and its first step may be replayed.
        if block>0 and calls==2:
            enabled=mode=='on' or runtime.turn['id'].startswith('candidate-')
            start=time.monotonic()
            record=finish_predecessor(runtime.pipeline,block,
                getattr(runtime.pipeline,'gap_outputs',[]),enabled=enabled)
            p0.ACTIVE[0].add('ready_output_boundary',start,time.monotonic(),
                policy='after_two_dit_calls',dit_calls_completed=calls,**record)
        return result
    transport.Turn.__init__=initialize;BoundedVideoPipeline.consume=consume
    p0.resident.Runtime.after_audio=after_audio;p0.timed=timed
    try:p0.main()
    finally:
        transport.Turn.__init__=original_init;BoundedVideoPipeline.consume=original_consume
        p0.resident.Runtime.after_audio=original_audio;p0.timed=original_timed
        active[0]=None


if __name__=='__main__':main()

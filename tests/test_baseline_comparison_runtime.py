"""Exercise the new entry's real hooks with CPU-only model/backend stand-ins."""
import json
import os
from pathlib import Path
from types import SimpleNamespace, ModuleType
import tempfile
import unittest
from unittest.mock import patch

from scripts import hopper_baseline_comparison as entry
from scripts import hopper_resident_p0 as p0
from model_liveact.bounded_video_pipeline import BoundedVideoPipeline
from scripts.baseline_comparison_config import configuration


class Backend:
    def __init__(self, log):self.log=log
    def submit(self, block, latent, asynchronous):return {'block':block}
    def finish(self, job):
        block=job['block'];self.log.append(('finish',block))
        return SimpleNamespace(shape=(1,3,21 if block==0 else 32),is_cuda=False)
    def close(self):pass


class EntryTests(unittest.TestCase):
    def exercise(self, variant):
        cfg=configuration(variant,allow_n1=True)
        module=ModuleType('model_liveact.model_memory_sp')
        class WanModel:
            def forward(self,*args,**kwargs):return None
        module.WanModel=WanModel
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);task=folder/'task';task.mkdir()
            receipt=dict(duration_limit=15,allow_n1=True,ffmpeg_runtime={'source':'/shared/ffmpeg','binary':'/local/ffmpeg','files':[]})
            (folder/'receipt.json').write_text(json.dumps(receipt))
            (task/'streaming-audio-x-rank-0.jsonl').write_text(json.dumps({'packet_samples':cfg.packet_samples})+'\n')
            control=dict(turn_id='neutral-request',variant=variant,phase='preflight',state_audit=False,probe=False)
            cuda=SimpleNamespace(memory_allocated=lambda:100,memory_reserved=lambda:200)
            runtime=SimpleNamespace(turn={'id':'neutral-request','directory':str(task)},rank=0,
                generator=SimpleNamespace(torch=SimpleNamespace(cuda=cuda,get_num_threads=lambda:8),dist=SimpleNamespace()),
                source=SimpleNamespace(source_eof=False),writer=None)
            log=[];out=[]
            runtime.pipeline=BoundedVideoPipeline(Backend(log),mode='overlap',target_frames=85,expected_blocks=3)
            def start(*args):
                runtime.writer=SimpleNamespace(report=lambda:{'encoder_mode':os.environ['LIVEACT_H6_ENCODER'],'layout':'packed'})
            def encode():
                p0.ACTIVE[0]=p0.Trace(runtime)
                p0.resident.Runtime.start(runtime,0,{'_baseline_comparison':control},{0:{}})
                for block in range(3):
                    runtime.pipeline.begin_block(block);p0.ACTIVE[0].block=block
                    runtime.source.source_eof=block==2
                    p0.resident.Runtime.after_audio(runtime,block)
                    for call in range(1,4):
                        p0.timed('dit_host_forward',lambda b=block,c=call:log.append(('dit',b,c)))
                    runtime.pipeline.consume(block,None,out)
                runtime.pipeline.flush(out)
                p0.resident.Runtime.finish(runtime,0)
            original_timed=p0.timed;original_start=p0.resident.Runtime.start
            with patch.dict(os.environ,{'SLURM_JOB_ID':'123','LIVEACT_COMPARISON_RECEIPT':str(folder/'receipt.json')}),\
                 patch.dict('sys.modules',{'model_liveact.model_memory_sp':module}),\
                 patch.object(entry,'verify_receipt'),\
                 patch.object(p0.resident.Runtime,'start',start),\
                 patch.object(p0.resident.Runtime,'finish',lambda *_:None),\
                 patch.object(p0.resident.Runtime,'after_audio',lambda *_:None),\
                 patch.object(p0.encoder,'main',encode),\
                 patch.object(p0,'main',lambda:p0.replay_entry.main()):
                try:entry.main()
                finally:p0.ACTIVE[0]=None
            self.assertIs(p0.timed,original_timed)
            self.assertIs(p0.resident.Runtime.start,original_start)
            record=json.loads((task/'effective-config-rank-0.json').read_text())
            self.assertEqual(record['config'],cfg.record())
            self.assertEqual(record['encoder']['encoder_mode'],'optimized' if cfg.packed_pixels else 'baseline')
            self.assertEqual([x['output_block'] for x in record['completions']],[0,1,2])
            self.assertEqual(runtime.pipeline.max_pending,2 if cfg.drain_after_dit is None else 1)
            before=log.index(('finish',1))
            if cfg.drain_after_dit:
                self.assertLess(log.index(('dit',2,cfg.drain_after_dit)),before)
                self.assertGreater(log.index(('dit',2,cfg.drain_after_dit+1)),before)
            else:self.assertLess(log.index(('dit',2,3)),before)
            self.assertTrue(record['completions'][1]['source_eof'])

    def test_all_seven_paths_and_hooks_restore(self):
        for variant in ('B0','B5',*[f'B5-minus-O{i}' for i in range(1,6)]):
            with self.subTest(variant=variant):self.exercise(variant)

    def test_n1_has_one_deterministic_boundary_including_eos(self):
        self.exercise('N1')


if __name__=='__main__':unittest.main()

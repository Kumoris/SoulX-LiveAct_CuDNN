import unittest
from unittest.mock import patch
from types import SimpleNamespace
import tempfile
from model_liveact.denoise_output_boundary import finish_predecessor
from tests import test_ready_output_drain as fixture_cases


class DenoiseOutputTests(unittest.TestCase):
    def test_actual_wrapper_finishes_only_after_second_call_and_keeps_pcm100(self):
        from scripts import hopper_resident_gap_step as entry
        with tempfile.TemporaryDirectory() as root:
            def run():
                for name in ['control-c2','candidate-c2']:
                    turn=entry.transport.Turn(root,name,{},.05)
                    try:
                        turn.push(0,bytes(3200))
                        self.assertEqual(turn.queue.read_packet(),(bytes(3200),False))
                    finally:turn.cancel()
                    b,p,out=fixture_cases.ReadyOutputTests().make();p.gap_outputs=out
                    runtime=SimpleNamespace(pipeline=p,turn={'id':name})
                    entry.p0.resident.Runtime.after_audio(runtime,2)
                    token=object()
                    self.assertIs(entry.p0.timed('dit_host_forward',lambda:token),token)
                    self.assertEqual(b.finishes,[0])
                    entry.p0.timed('dit_host_forward',lambda:token)
                    self.assertEqual(b.finishes,[0,1] if name.startswith('candidate-') else [0])
                    entry.p0.timed('dit_host_forward',lambda:token)
                    p.begin_block(2);p.consume(2,None,out);p.flush(out)
                    self.assertEqual(b.finishes,[0,1,2])
            with patch.dict('os.environ',{'LIVEACT_GAP_DRAIN':'compare','LIVEACT_P0_CANDIDATE':'pcm100'}),\
                 patch.object(entry.p0.resident.Runtime,'after_audio',lambda *_:None),\
                 patch.object(entry.p0,'timed',lambda stage,func,*a,**kw:func(*a,**kw)),\
                 patch.object(entry.p0,'ACTIVE',[SimpleNamespace(add=lambda *a,**kw:None)]),\
                 patch.object(entry.p0,'main',run):
                entry.main()

    def test_different_rank_readiness_does_not_change_collective_order(self):
        pairs=[fixture_cases.ReadyOutputTests().make() for _ in range(2)]
        pairs[0][0].ready=True;pairs[1][0].ready=False
        for backend,pipeline,out in pairs:
            record=finish_predecessor(pipeline,2,out,enabled=True)
            self.assertTrue(record['drained'])
            pipeline.begin_block(2);pipeline.consume(2,None,out);pipeline.flush(out)
            self.assertEqual(backend.finishes,[0,1,2])
            self.assertEqual(pipeline.effective_frames,85)
    def test_off_eos_partial_tail_and_cancel(self):
        b,p,out=fixture_cases.ReadyOutputTests().make(frames=60,blocks=3)
        self.assertFalse(finish_predecessor(p,2,out,enabled=False)['drained'])
        p.begin_block(2);p.consume(2,None,out);p.flush(out)
        self.assertEqual(p.completed[-1]['effective_frames'],7)
        p.close()
        with self.assertRaises(ValueError):finish_predecessor(p,2,out,enabled=True)


if __name__=='__main__':unittest.main()

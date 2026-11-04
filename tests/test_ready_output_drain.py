from concurrent.futures import Future
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import tempfile
import numpy as np

from model_liveact.bounded_video_pipeline import BoundedVideoPipeline
from model_liveact.ready_output_drain import drain_ready


class Backend:
    def __init__(self):
        self.ready = True
        self.finishes = []
        self.closed = False
    def submit(self, block, latent, asynchronous):
        future = Future()
        future.set_result(dict(block=block, ready=SimpleNamespace(query=lambda: self.ready)))
        return future
    def finish(self, future):
        block = future.result()['block'];self.finishes.append(block)
        return np.zeros((1,3,21 if block == 0 else 32,1,1))
    def close(self): self.closed = True


class ReadyOutputTests(unittest.TestCase):
    def make(self, frames=85, blocks=3):
        backend=Backend();outputs=[]
        pipeline=BoundedVideoPipeline(backend,mode='overlap',target_frames=frames,expected_blocks=blocks)
        for block in [0,1]:
            pipeline.begin_block(block);pipeline.consume(block,None,outputs)
        self.assertEqual(backend.finishes,[0])
        return backend,pipeline,outputs

    def test_ready_predecessor_published_before_next_compute_and_eos_exact(self):
        backend,p,outputs=self.make();votes=[]
        record=drain_ready(p,2,outputs,enabled=True,agree=lambda x:votes.append(x) or x)
        self.assertTrue(record['drained']);self.assertEqual(votes,[True])
        self.assertEqual(backend.finishes,[0,1]);self.assertFalse(p.pending)
        p.begin_block(2);p.consume(2,None,outputs);p.flush(outputs)
        self.assertEqual(backend.finishes,[0,1,2]);self.assertEqual(p.effective_frames,85)
        self.assertLessEqual(p.max_pending,2)

    def test_disabled_not_ready_or_peer_not_ready_preserves_original_overlap(self):
        for enabled,ready,peer in [(False,True,True),(True,False,True),(True,True,False)]:
            backend,p,outputs=self.make();backend.ready=ready
            record=drain_ready(p,2,outputs,enabled=enabled,agree=lambda x:x and peer)
            self.assertFalse(record['drained']);self.assertEqual(backend.finishes,[0])
            p.begin_block(2);p.consume(2,None,outputs);p.flush(outputs)
            self.assertEqual(backend.finishes,[0,1,2]);self.assertEqual(p.max_pending,2)

    def test_first_boundary_votes_and_short_eos_keeps_partial_tail(self):
        b,p,out=self.make(frames=50,blocks=2)
        p.flush(out);self.assertEqual(p.completed[-1]['effective_frames'],29)
        b2=Backend();p2=BoundedVideoPipeline(b2,mode='overlap',target_frames=21,expected_blocks=1)
        votes=[];record=drain_ready(p2,0,[],enabled=True,agree=lambda x:votes.append(x) or x)
        self.assertEqual(votes,[False]);self.assertIsNone(record['pending_block'])

    def test_cancel_pending_then_new_sequence_has_no_retained_outputs(self):
        b,p,out=self.make();p.close();self.assertTrue(b.closed);self.assertFalse(p.pending)
        with self.assertRaises(ValueError):drain_ready(p,2,out,enabled=True,agree=lambda x:x)
        b,p,out=self.make();drain_ready(p,2,out,enabled=True,agree=lambda x:x)
        self.assertEqual(b.finishes,[0,1]);self.assertEqual(len(out),2)

    def test_undone_future_never_blocks_and_bad_rank_agreement_rejected(self):
        b,p,out=self.make();block,_,at=p.pending[0];p.pending[0]=(block,Future(),at)
        self.assertFalse(drain_ready(p,2,out,enabled=True,agree=lambda x:x)['drained'])
        with self.assertRaises(ValueError):drain_ready(p,2,out,enabled=True,agree=lambda x:True)

    def test_entry_enables_pcm100_for_control_and_candidate_and_restores_hooks(self):
        from scripts import hopper_resident_gap as entry
        original=entry.transport.Turn.__init__
        with tempfile.TemporaryDirectory() as root:
            def run():
                for name in ['control-c2','candidate-c2']:
                    turn=entry.transport.Turn(root,name,{},.05)
                    try:
                        turn.push(0,bytes(3200))
                        self.assertEqual(turn.queue.p0_packet_samples,1600)
                        self.assertEqual(turn.queue.read_packet(),(bytes(3200),False))
                    finally:turn.cancel()
            with patch.dict('os.environ',{'LIVEACT_GAP_DRAIN':'compare','LIVEACT_P0_CANDIDATE':'pcm100'}),patch.object(entry.p0,'main',run):
                entry.main()
        self.assertIs(entry.transport.Turn.__init__,original)


if __name__ == '__main__':unittest.main()

import unittest
import torch

from model_liveact.first_step_replay import FirstStepReplay


class ReplayTests(unittest.TestCase):
    def fixture(self):
        model=torch.nn.Linear(2,2).eval()
        cache={layer:{'k':torch.zeros(2,3),'v':torch.zeros(2,3)} for layer in range(2)}
        kwargs=dict(t=torch.tensor([1000]),context=[torch.ones(2,2)],clip_fea=torch.ones(2),
            y=torch.ones(2),ref_target_masks=torch.ones(2),audio=torch.ones(2),kv_cache=cache,
            start_idx=0,end_idx=6,skip_audio=True,update_cache=False)
        calls=[]
        def forward(model,x,**kw):
            calls.append(True)
            output=x[0]*2+kw['context'][0].sum()
            for layer,row in kw['kv_cache'].items():
                row['k'].fill_(output.sum()+layer);row['v'].fill_(output.sum()-layer)
            return output
        return model,cache,kwargs,calls,forward

    def test_replay_preserves_output_kv_storage_and_rng_with_different_audio(self):
        model,cache,kw,calls,forward=self.fixture();replay=FirstStepReplay(torch,lambda v:v)
        replay.begin(cache,enabled=True);expected=replay.call(forward,model,[torch.ones(2)],**kw)
        saved={i:{k:v.clone() for k,v in row.items()} for i,row in cache.items()}
        pointers={i:{k:v.data_ptr() for k,v in row.items()} for i,row in cache.items()}
        for row in cache.values():
            for value in row.values(): value.zero_()
        rng=torch.get_rng_state();replay.begin(cache,enabled=True)
        actual=replay.call(forward,model,[torch.ones(2)],**dict(kw,audio=torch.full((2,),99.)))
        self.assertEqual(len(calls),2)  # Original plus zero-audio canary; no replay forward.
        self.assertTrue(torch.equal(expected,actual));self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(replay.stats['hits'],1)
        for i,row in cache.items():
            for key,value in row.items():
                self.assertTrue(torch.equal(value,saved[i][key]));self.assertEqual(value.data_ptr(),pointers[i][key])

    def test_changed_condition_or_remote_miss_prevents_reuse(self):
        model,cache,kw,calls,forward=self.fixture();decisions=[]
        def agree(value):
            decisions.append(value)
            return False if len(decisions)==4 else value  # Another rank misses next hit.
        replay=FirstStepReplay(torch,agree)
        replay.begin(cache,enabled=True);replay.call(forward,model,[torch.ones(2)],**kw)
        replay.begin(cache,enabled=True);replay.call(forward,model,[torch.ones(2)],**kw)
        self.assertEqual(len(calls),4)
        changed=dict(kw,context=[torch.zeros(2,2)])
        replay.begin(cache,enabled=True);replay.call(forward,model,[torch.ones(2)],**changed)
        self.assertEqual(len(calls),6)

    def test_audio_dependence_is_detected_before_replay_is_enabled(self):
        model,cache,kw,calls,forward=self.fixture();replay=FirstStepReplay(torch,lambda v:v)
        def bad(model,x,**kw): return forward(model,x,**kw)+kw['audio'].sum()
        replay.begin(cache,enabled=True)
        with self.assertRaisesRegex(ValueError,'depends on audio'): replay.call(bad,model,[torch.ones(2)],**kw)
        self.assertIsNone(replay.entry)

    def test_new_noise_or_in_place_weight_update_recomputes_first_step(self):
        model,cache,kw,calls,forward=self.fixture();replay=FirstStepReplay(torch,lambda v:v)
        def weighted(model,x,**kw): return forward(model,x,**kw)+model.weight.sum()
        with torch.no_grad():
            replay.begin(cache,enabled=True)
            first=replay.call(weighted,model,[torch.ones(2)],**kw)
            replay.begin(cache,enabled=True)
            changed_noise=replay.call(weighted,model,[torch.zeros(2)],**kw)
            self.assertFalse(torch.equal(first,changed_noise))
            model.weight.add_(1.)
            replay.begin(cache,enabled=True)
            changed_weights=replay.call(weighted,model,[torch.zeros(2)],**kw)
            self.assertFalse(torch.equal(changed_noise,changed_weights))
            replay.begin(cache,enabled=True)
            repeated=replay.call(weighted,model,[torch.zeros(2)],**kw)
        self.assertTrue(torch.equal(changed_weights,repeated))
        self.assertEqual(len(calls),6)  # Three misses plus canaries, then one hit.
        self.assertEqual(replay.stats['hits'],1)

    def test_rng_consumption_is_rejected(self):
        model,cache,kw,calls,forward=self.fixture();replay=FirstStepReplay(torch,lambda v:v)
        def random(model,x,**kw): return forward(model,x,**kw)+torch.rand(())
        replay.begin(cache,enabled=True)
        with self.assertRaisesRegex(ValueError,'changed RNG'): replay.call(random,model,[torch.ones(2)],**kw)


if __name__=='__main__': unittest.main()

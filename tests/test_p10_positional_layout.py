"""Actual-source RoPE and stateful attention checks without CUDA imports."""
import ast
import math
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from model_liveact.positional_layout import RopeLayoutSession

ROOT = Path(__file__).resolve().parents[1]


def actual_module():
    path = ROOT / 'model_liveact/model_memory_sp.py'
    source = ast.parse(path.read_text())
    names = {'rope_params','causal_rope_apply','rope_apply','WanRMSNorm','WanSelfAttention'}
    nodes = [n for n in source.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    module = ModuleType('actual_cpu_sp')
    def attention_factory(**kwargs):
        def call(_, *, query, key, value, window_size):
            return F.scaled_dot_product_attention(query.transpose(1,2),key.transpose(1,2),
                value.transpose(1,2)).transpose(1,2)
        return call
    module.__dict__.update(torch=torch,nn=nn,math=math,os=os,
        AttnType=SimpleNamespace(TORCH_FLASH='original'),xFuserLongContextAttention=attention_factory)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),module.__dict__)
    def cpu_indices(instance, frame_len, world_size):
        instance.kv_idx0=torch.arange(6*frame_len//world_size)
        instance.kv_idx2=torch.arange(14*frame_len//world_size)
    module.WanSelfAttention.init_kvidx=cpu_indices
    return module


def frequencies(module, dim=16):
    return torch.cat([module.rope_params(64,dim-4*(dim//6)),
        module.rope_params(64,2*(dim//6)),module.rope_params(64,2*(dim//6))],dim=1)


class PositionalLayoutTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.module=actual_module()
        self.session=RopeLayoutSession(self.module,'tables')
        self.freqs=frequencies(self.module)

    def tearDown(self):
        self.session.close()

    def test_exact_query_and_key_for_both_ranks_and_block_sizes(self):
        with torch.no_grad():
            for rank in (0,1):
                for first in (True,False):
                    frames=6 if first else 8; tokens=frames*4//2
                    grid=torch.tensor([[frames,2,2]])
                    q=torch.randn(1,tokens,2,16,dtype=torch.bfloat16)
                    k=torch.randn(1,12 if first else 28,2,16,dtype=torch.bfloat16)
                    fl=[[0,3]] if first else [[0,3],[3,7]]
                    rl=[[3*rank,3+3*rank]] if first else [[3*rank,3+3*rank],[6+4*rank,10+4*rank]]
                    for _ in range(2):
                        self.assertTrue(torch.equal(self.module.causal_rope_apply(q,grid,self.freqs,2,rank,
                            start_frame=0 if first else 6),self.session.causal(q,grid,self.freqs,2,rank,
                            start_frame=0 if first else 6)))
                        self.assertTrue(torch.equal(self.module.rope_apply(k,grid,self.freqs,fl,rl),
                            self.session.rope(k,grid,self.freqs,fl,rl)))
        self.assertEqual(self.session.report()['table_bypasses'],0)

    def test_inplace_frequency_and_new_identity_invalidate(self):
        q=torch.randn(1,12,2,16);grid=torch.tensor([[6,2,2]])
        with torch.no_grad():
            self.session.causal(q,grid,self.freqs,2,0)
            self.freqs.mul_(0.7+0.2j)
            for freq in (self.freqs,self.freqs.clone()):
                self.assertTrue(torch.equal(self.module.causal_rope_apply(q,grid,freq,2,0),
                    self.session.causal(q,grid,freq,2,0)))
        self.assertEqual(self.session.report()['frequency_invalidations'],2)

    def test_task_reset_bounded_tables_rng_and_inputs(self):
        self.session.max_tables=2;q=torch.randn(1,12,2,16);grid=torch.tensor([[6,2,2]])
        q_copy,f_copy=q.clone(),self.freqs.clone();rng=torch.get_rng_state().clone()
        with torch.no_grad():
            for start in range(10):self.session.causal(q,grid,self.freqs,2,0,start_frame=start)
        self.assertEqual(self.session.report()['resident_tables'],2)
        self.assertTrue(torch.equal(q,q_copy) and torch.equal(self.freqs,f_copy))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.session.clear();self.assertEqual(self.session.report()['resident_tables'],0)

    def test_gradients_and_inference_tensors_bypass(self):
        q=torch.randn(1,12,2,16,requires_grad=True);grid=torch.tensor([[6,2,2]])
        self.session.causal(q,grid,self.freqs,2,0).sum().backward()
        self.assertIsNotNone(q.grad)
        with torch.inference_mode():
            freq=self.freqs.clone()
            self.assertTrue(torch.equal(self.module.causal_rope_apply(q.detach(),grid,freq,2,0),
                self.session.causal(q.detach(),grid,freq,2,0)))
        self.assertEqual(self.session.report()['resident_tables'],0)
        self.assertEqual(self.session.report()['table_bypasses'],2)

    def test_prefix_alias_mutation_guard_and_grad_fallback(self):
        self.session.mode='prefix-views';idx=torch.arange(12);x=torch.randn(1,28,2,16)
        self.session.register_indices(idx)
        with torch.no_grad():
            view=self.session.prefix(x,idx)
            self.assertEqual(view.data_ptr(),x.data_ptr())
            self.assertTrue(torch.equal(view,x[:,idx]))
            idx[0]=2
            self.assertTrue(torch.equal(self.session.prefix(x,idx),x[:,idx]))
        self.assertTrue(torch.equal(self.session.prefix(x,idx),x[:,idx]))
        self.assertEqual(self.session.report()['prefix_hits'],1)
        self.assertEqual(self.session.report()['prefix_fallbacks'],2)

    def test_noncanonical_prefix_rejected(self):
        with self.assertRaises(ValueError):self.session.register_indices(torch.tensor([0,2,1]))

    def test_complete_attention_and_kv_updates_match_actual_source(self):
        for mode in ('tables','prefix-views'):
            for rank in (0,1):
                with self.subTest(mode=mode,rank=rank):
                    base_module,candidate_module=actual_module(),actual_module()
                    base=base_module.WanSelfAttention(32,2).to(torch.bfloat16).eval()
                    candidate=candidate_module.WanSelfAttention(32,2).to(torch.bfloat16).eval()
                    candidate.load_state_dict(base.state_dict())
                    session=RopeLayoutSession(candidate_module,mode);session.install()
                    base.init_kvidx(4,2);candidate.init_kvidx(4,2)
                    caches=[{'k':torch.zeros(1,28,2,16,dtype=torch.bfloat16),
                        'v':torch.zeros(1,28,2,16,dtype=torch.bfloat16),'offload_cache':False,
                        'mean_memory':False} for _ in range(2)]
                    weights={k:v.clone() for k,v in candidate.state_dict().items()}
                    freq=frequencies(base_module)
                    try:
                        with torch.no_grad():
                            for block in range(4):
                                first=block==0;frames=6 if first else 8
                                x=torch.randn(1,frames*2,32,dtype=torch.bfloat16)
                                args=(torch.tensor([frames*4]),torch.tensor([[frames,2,2]]),
                                      freq,2,rank)
                                kwargs=dict(start_idx=0 if first else 24,end_idx=24 if first else 56,
                                            update_cache=block>1)
                                y0=base(x,*args,kv_cache=caches[0],**kwargs)[0]
                                rng=torch.get_rng_state().clone()
                                y1=candidate(x,*args,kv_cache=caches[1],**kwargs)[0]
                                self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                                self.assertTrue(torch.equal(y0,y1))
                                for key in ('k','v'):self.assertTrue(torch.equal(caches[0][key],caches[1][key]))
                        for key,value in weights.items():self.assertTrue(torch.equal(value,candidate.state_dict()[key]))
                        if mode=='prefix-views':self.assertEqual(session.report()['prefix_hits'],8)
                    finally:session.close()
                    self.assertIs(candidate_module.causal_rope_apply,session.original_causal)


if __name__=='__main__':unittest.main()

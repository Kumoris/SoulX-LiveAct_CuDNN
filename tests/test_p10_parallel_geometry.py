"""Actual-source CPU equivalence and virtual SP2/SP4 cache/temporal mapping."""
import ast
import math
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
import unittest

import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange

from model_liveact.parallel_geometry import ParallelGeometry, ParallelGeometrySession
from tests.test_p10_positional_layout import frequencies

ROOT = Path(__file__).resolve().parents[1]


def actual_module(rank=0):
    path = ROOT/'model_liveact/model_memory_sp.py'
    names = {'rope_params', 'rope_apply', 'causal_rope_apply', 'WanRMSNorm',
             'WanSelfAttention', 'SingleStreamAttention'}
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    module = ModuleType('actual_parallel_cpu')
    def attention_factory(**kwargs):
        def call(_, *, query, key, value, window_size):
            return F.scaled_dot_product_attention(query.transpose(1,2), key.transpose(1,2),
                                                  value.transpose(1,2)).transpose(1,2)
        return call
    module.__dict__.update(torch=torch, nn=nn, math=math, os=os, rearrange=rearrange,
        USE_SAGEATTN=False, AttnType=SimpleNamespace(TORCH_FLASH='original'),
        xFuserLongContextAttention=attention_factory,
        get_sequence_parallel_rank=lambda:rank)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), module.__dict__)
    def indices(instance, frame_len, world):
        instance.kv_idx0 = torch.arange(6*frame_len//world)
        instance.kv_idx2 = torch.arange(14*frame_len//world)
    module.WanSelfAttention.init_kvidx = indices
    return module


def cache(tokens, heads=2, width=16, mean=False):
    return dict(k=torch.zeros(1,tokens,heads,width,dtype=torch.bfloat16),
                v=torch.zeros(1,tokens,heads,width,dtype=torch.bfloat16),
                offload_cache=False, fp8_kv_cache=False, mean_memory=mean)


class ParallelGeometryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_sp2_actual_forward_and_compression_exact(self):
        for rank in (0,1):
            for mean in (False,True):
                base_module, candidate_module = actual_module(rank), actual_module(rank)
                base = base_module.WanSelfAttention(32,2).to(torch.bfloat16).eval()
                candidate = candidate_module.WanSelfAttention(32,2).to(torch.bfloat16).eval()
                candidate.load_state_dict(base.state_dict())
                session = ParallelGeometrySession(candidate_module);session.install()
                base.init_kvidx(10,2);candidate.init_kvidx(10,2)
                caches = [cache(70,mean=mean) for _ in range(2)]
                freq = frequencies(base_module)
                try:
                    with torch.no_grad():
                        for block in range(4):
                            first = block==0; frames = 6 if first else 8
                            x = torch.randn(1,frames*5,32,dtype=torch.bfloat16)
                            args = (torch.tensor([frames*10]),torch.tensor([[frames,2,5]]),freq,2,rank)
                            kw = dict(start_idx=0 if first else 60,end_idx=60 if first else 140,
                                      update_cache=block>1)
                            y0 = base(x,*args,kv_cache=caches[0],**kw)[0]
                            rng = torch.get_rng_state().clone()
                            y1 = candidate(x,*args,kv_cache=caches[1],**kw)[0]
                            self.assertTrue(torch.equal(y0,y1))
                            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                            for key in ('k','v'):
                                self.assertTrue(torch.equal(caches[0][key],caches[1][key]))
                finally:
                    session.close()
                self.assertEqual(candidate_module.WanSelfAttention.forward,session.original_forward)

    def test_sp4_cache_compression_equals_virtual_sp2(self):
        frame=10;module=actual_module();session=ParallelGeometrySession(module)
        for mean in (False,True):
            instances=[module.WanSelfAttention(32,2).to(torch.bfloat16).eval() for _ in range(2)]
            instances[1].load_state_dict(instances[0].state_dict())
            virtual=[cache(70,mean=mean) for _ in range(2)]
            shards=[cache(35,mean=mean) for _ in range(4)]
            with torch.no_grad():
                for block in range(4):
                    first=block==0;frames=6 if first else 8
                    global_k=torch.randn(1,frames*frame,2,16,dtype=torch.bfloat16)
                    global_v=torch.randn_like(global_k)
                    before=[torch.cat((c['k'],c['v']),dim=0).clone() for c in shards]
                    session.gather=lambda tensor,g:before[g.virtual_rank*2:g.virtual_rank*2+2]
                    for rank in (0,1):
                        session.prepare_cache(instances[rank],virtual[rank]['k'],virtual[rank]['v'],
                            global_k.chunk(2,dim=1)[rank],global_v.chunk(2,dim=1)[rank],virtual[rank],
                            torch.tensor([[frames,2,5]]),2,rank,0 if first else 60,
                            60 if first else 140,block>1)
                    for rank in range(4):
                        session.prepare_cache(instances[rank//2],shards[rank]['k'],shards[rank]['v'],
                            global_k.chunk(4,dim=1)[rank],global_v.chunk(4,dim=1)[rank],shards[rank],
                            torch.tensor([[frames,2,5]]),4,rank,0 if first else 60,
                            60 if first else 140,block>1)
                    for rank in (0,1):
                        g=ParallelGeometry(frame,4,rank*2)
                        for key in ('k','v'):
                            reconstructed=g.reconstruct_virtual([shards[rank*2][key],shards[rank*2+1][key]])
                            self.assertTrue(torch.equal(reconstructed,virtual[rank][key]))

    def test_partial_frame_audio_matches_actual_sp2_global_tokens(self):
        module=actual_module();session=ParallelGeometrySession(module)
        for qk_norm in (False,True):
            audio=module.SingleStreamAttention(32,8,2,True,qk_norm,module.WanRMSNorm).eval()
            states=torch.randn(1,14,3,8)
            with torch.no_grad():
                for frames,start in ((6,0),(8,6)):
                    full=torch.randn(1,frames*10,32)
                    expected=torch.cat([audio(full.chunk(2,dim=1)[rank],states,2,rank,
                        shape=(frames,2,5),start_f=start) for rank in (0,1)],dim=1)
                    for world in (2,4):
                        actual=torch.cat([session.audio(audio,full.chunk(world,dim=1)[rank],states,
                            world,rank,shape=(frames,2,5),start_f=start) for rank in range(world)],dim=1)
                        torch.testing.assert_close(actual,expected,rtol=2e-6,atol=2e-6)
        self.assertGreater(session.counts['partial_audio_segments'],0)

    def test_sp4_rotary_token_identity_matches_actual_sp2(self):
        module=actual_module();session=ParallelGeometrySession(module);freq=frequencies(module)
        with torch.no_grad():
            for first in (True,False):
                allkeys=torch.randn(1,140,2,16,dtype=torch.bfloat16)
                expected=[];actual=[];indices=[]
                for rank in (0,1):
                    g=ParallelGeometry(10,2,rank);ids=g.key_ids(first,'cpu')
                    x=allkeys[:,ids]
                    fl=[[0,3]] if first else [[0,3],[3,7]]
                    rl=[[3*rank,3+3*rank]] if first else [[3*rank,3+3*rank],[6+4*rank,10+4*rank]]
                    expected.append(module.rope_apply(x,torch.tensor([[6 if first else 8,2,5]]),freq,fl,rl).to(torch.bfloat16))
                for rank in range(4):
                    g=ParallelGeometry(10,4,rank);ids=g.key_ids(first,'cpu')
                    actual.append(session.key_rope(allkeys[:,ids],torch.tensor([[6 if first else 8,2,5]]),
                        freq,((10,4,rank,first,torch.device('cpu')),ids)).to(torch.bfloat16))
                    indices.append(ids)
                order=torch.cat(indices).argsort()
                ref_ids=torch.cat([ParallelGeometry(10,2,rank).key_ids(first,'cpu') for rank in (0,1)])
                self.assertTrue(torch.equal(torch.cat(actual,dim=1)[:,order],
                                            torch.cat(expected,dim=1)[:,ref_ids.argsort()]))

    def test_sp8_and_uneven_shards_rejected(self):
        for args in ((1170,8,0),(3,4,0),(10,4,4)):
            with self.assertRaises(ValueError):ParallelGeometry(*args)


if __name__=='__main__':unittest.main()

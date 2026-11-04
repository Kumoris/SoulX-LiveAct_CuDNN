import unittest

import torch

from model_liveact.kv_cache_state import reset_kv_cache
from tests.test_p10_parallel_geometry import actual_module, cache
from tests.test_p10_positional_layout import frequencies


class CacheStateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_reset_all_steps_layers_and_fp8_scales_in_place(self):
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            entries = {step: {layer: dict(
                k=torch.full((1, 7, 2, 16), float('nan')).to(dtype),
                v=torch.full((1, 7, 2, 16), 3.).to(dtype),
                k_scale=torch.full((1, 7, 2, 1), float('nan')),
                v_scale=torch.full((1, 7, 2, 1), 0.25),
                mean_memory=False, offload_cache=True)
                for layer in range(40)} for step in range(3)}
            pointers = [[e[k].data_ptr() for k in ('k', 'v', 'k_scale', 'v_scale')]
                        for layers in entries.values() for e in layers.values()]
            rng = torch.get_rng_state().clone()
            self.assertEqual(reset_kv_cache(entries), 240)
            for index, entry in enumerate(e for layers in entries.values() for e in layers.values()):
                self.assertEqual(pointers[index], [entry[k].data_ptr() for k in ('k', 'v', 'k_scale', 'v_scale')])
                for role in ('k', 'v'):
                    self.assertEqual(entry[role].dtype, dtype)
                    self.assertTrue(torch.equal(entry[role].float(), torch.zeros_like(entry[role].float())))
                    self.assertTrue(torch.equal(entry[role + '_scale'], torch.ones_like(entry[role + '_scale'])))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_restart_after_dirty_history_matches_fresh_actual_attention(self):
        # Run the repository's actual SP2 attention/cache code on CPU. A
        # partially failed request can leave NaNs anywhere in all three caches.
        for rank in (0, 1):
            module = actual_module(rank)
            attention = module.WanSelfAttention(32, 2).to(torch.bfloat16).eval()
            attention.init_kvidx(10, 2)
            freq = frequencies(module)
            dirty = {step: {0: cache(70)} for step in range(3)}
            fresh = {step: {0: cache(70)} for step in range(3)}
            for layers in dirty.values():
                layers[0]['k'].fill_(float('nan'))
                layers[0]['v'].fill_(float('nan'))
            reset_kv_cache(dirty)
            with torch.no_grad():
                for block in range(6):
                    frames = 6 if block == 0 else 8
                    for step in range(3):
                        x = torch.randn(1, frames * 5, 32, dtype=torch.bfloat16)
                        args = (torch.tensor([frames * 10]), torch.tensor([[frames, 2, 5]]), freq, 2, rank)
                        kwargs = dict(start_idx=0 if block == 0 else 60,
                                      end_idx=60 if block == 0 else 140, update_cache=block > 1)
                        expected = attention(x, *args, kv_cache=fresh[step][0], **kwargs)[0]
                        result = attention(x, *args, kv_cache=dirty[step][0], **kwargs)[0]
                        self.assertTrue(torch.equal(result, expected))
                        for role in ('k', 'v'):
                            self.assertTrue(torch.equal(dirty[step][0][role], fresh[step][0][role]))


if __name__ == '__main__':
    unittest.main()

"""One bounded, exact replay of the first audio-free denoising call.

Only arm this after resetting an independent turn's three KV caches. Every
rank must agree on a hit before any rank skips model collectives. A miss runs
an additional zero-audio canary and checks output, all K/V and RNG equality.
"""
import time


class FirstStepReplay:
    def __init__(self, torch, agree):
        self.torch, self.agree = torch, agree
        self.entry = None
        self.armed = False

    def begin(self, cache, *, enabled):
        self.cache = cache
        self.enabled = enabled
        self.armed = True
        self.stats = dict(enabled=enabled, hits=0, misses=0, canary_verified=False,
                          snapshot_bytes=self.snapshot_bytes(), host_seconds=0.)

    def snapshot_bytes(self):
        return 0 if self.entry is None else sum(t.numel()*t.element_size()
            for pair in self.entry['kv'].values() for t in pair.values())

    def _conditions(self, model, x, kwargs):
        tensors = list(x)
        for name in ('t','clip_fea','y','ref_target_masks'):
            tensors.append(kwargs[name])
        tensors += list(kwargs['context'])
        scalar = (id(model), kwargs['start_idx'], kwargs['end_idx'],
                  tuple((p.data_ptr(),p._version) for p in model.parameters()))
        return scalar, tensors

    def _matches(self, scalar, tensors):
        if self.entry is None or scalar != self.entry['scalar'] or len(tensors) != len(self.entry['inputs']):
            return False
        return all(a.shape==b.shape and a.dtype==b.dtype and a.device==b.device and self.torch.equal(a,b)
                   for a,b in zip(tensors,self.entry['inputs']))

    def _rng(self, device):
        states = [self.torch.get_rng_state()]
        if device.type == 'cuda': states.append(self.torch.cuda.get_rng_state(device))
        return states

    def _same_rng(self, first, second):
        return all(self.torch.equal(a,b) for a,b in zip(first,second))

    def call(self, original, model, x, **kwargs):
        if not self.armed or kwargs.get('kv_cache') is not self.cache:
            return original(model,x,**kwargs)
        self.armed = False
        if (model.training or kwargs.get('skip_audio') is not True or kwargs.get('update_cache')
                or kwargs.get('start_idx') != 0 or kwargs.get('cross_kv_cache')):
            raise ValueError('First-step replay requires reset first-block inference with audio attention disabled')
        if any(row.get('fp8_kv_cache') or row.get('offload_cache') for row in self.cache.values()):
            raise ValueError('First-step replay only supports resident BF16 KV')
        started = time.monotonic()
        scalar, tensors = self._conditions(model,x,kwargs)
        hit = self.agree(self.enabled and self._matches(scalar,tensors))
        if hit:
            for layer, row in self.cache.items():
                for key in ('k','v'): row[key].copy_(self.entry['kv'][layer][key])
            output = self.entry['output'].clone()
            self.stats.update(hits=1, canary_verified=True, snapshot_bytes=self.snapshot_bytes(),
                              host_seconds=time.monotonic()-started)
            return output
        if not self.enabled:
            return original(model,x,**kwargs)
        self.entry = None
        inputs = [t.detach().clone() for t in tensors]
        before = self._rng(x[0].device)
        output = original(model,x,**kwargs)
        if not self.agree(self._same_rng(before,self._rng(x[0].device))):
            raise ValueError('Audio-free model call changed RNG; exact replay is not valid')
        saved = {layer:{key:row[key].detach().clone() for key in ('k','v')}
                 for layer,row in self.cache.items()}
        for row in self.cache.values():
            for key in ('k','v'): row[key].zero_()
        canary = original(model,x,**dict(kwargs,audio=self.torch.zeros_like(kwargs['audio'])))
        exact = (self.torch.equal(output,canary) and self._same_rng(before,self._rng(x[0].device))
                 and all(self.torch.equal(row[key],saved[layer][key])
                         for layer,row in self.cache.items() for key in ('k','v')))
        if not self.agree(exact):
            raise ValueError('First-step output/KV/RNG depends on audio or is not deterministic')
        self.entry = dict(scalar=scalar,inputs=inputs,output=output.detach().clone(),kv=saved)
        self.stats.update(misses=1,canary_verified=True,snapshot_bytes=self.snapshot_bytes(),
                          host_seconds=time.monotonic()-started)
        return output

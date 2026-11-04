"""Lifecycle operations for the three independent denoising-step caches."""


def reset_kv_cache(cache):
    """Restore allocation-time state in place at an independent task boundary.

    Call on every rank, before the first model forward. Do not call between
    blocks of a continuing video: that would discard its temporal context.
    CPU offload and FP8 storage keep their original device, dtype and buffers.
    """
    cleared = 0
    for layers in cache.values():
        for entry in layers.values():
            for role in ('k', 'v'):
                entry[role].detach().zero_()
                cleared += 1
                scale = entry.get(role + '_scale')
                if scale is not None:
                    scale.detach().fill_(1)
    return cleared

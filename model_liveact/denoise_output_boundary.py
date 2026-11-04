"""Move the existing predecessor finish to a fixed boundary in the next DiT.

Two current DiT calls leave useful overlap with the previous local VAE. Both
ranks use the same call count, independent of CUDA-query timing. No extra
finish, CUDA synchronization or collective is introduced.
"""


def finish_predecessor(pipeline, block, outputs, *, enabled):
    pipeline._main()
    if len(pipeline.pending)>1:
        raise ValueError('Expected at most one predecessor')
    previous=pipeline.pending[0] if pipeline.pending else None
    if previous and previous[0]!=block-1:
        raise ValueError('Unexpected predecessor block')
    if enabled and previous:pipeline._complete(outputs)
    return dict(block=block,pending_block=previous[0] if previous else None,
                enabled=enabled,drained=bool(enabled and previous))

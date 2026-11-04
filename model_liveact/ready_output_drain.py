"""Collect an already decoded predecessor before starting another DiT block.

All decisions and collectives remain on the owner thread. No CUDA wait/event
is added here: the unchanged backend.finish owns its existing completion waits.
"""


def local_ready(job):
    if isinstance(job, dict) or not job.done() or job.exception() is not None:
        return False
    return bool(job.result()['ready'].query())


def drain_ready(pipeline, block, outputs, *, enabled, agree):
    pipeline._main()
    if len(pipeline.pending) > 1:
        raise ValueError('Audio boundary must have at most one pending output')
    pending = pipeline.pending[0] if pipeline.pending else None
    if pending and pending[0] != block-1:
        raise ValueError('Only the immediate predecessor may be drained')
    ready = bool(pending and local_ready(pending[1]))
    # Every rank votes at every audio boundary, including the empty first block.
    # A single rank cannot move its VAE gather ahead of the other's DiT calls.
    approved = bool(agree(bool(enabled and ready)))
    if approved:
        if not pending or not ready or not enabled:
            raise ValueError('Invalid cross-rank readiness agreement')
        pipeline._complete(outputs)
    return dict(block=block, pending_block=pending[0] if pending else None,
                local_ready=ready, enabled=enabled, drained=approved)

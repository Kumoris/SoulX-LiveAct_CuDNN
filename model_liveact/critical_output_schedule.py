"""Deterministic owner-thread predecessor completion after audio conditioning."""
from model_liveact.denoise_output_boundary import finish_predecessor


def finish_after_audio(pipeline, block, outputs, *, enabled, source_eof=False):
    # No readiness-dependent branching, extra wait, queue, or collective.
    # Both ranks reach this same semantic boundary after receiving conditions.
    # EOS is delivered identically to both ranks. Retain the original overlap
    # once future input no longer provides a decoding interval.
    return finish_predecessor(pipeline, block, outputs, enabled=enabled and not source_eof)


def readiness_snapshot(pipeline):
    """Diagnostic only: query the existing event; never wait or launch work."""
    pipeline._main()
    if len(pipeline.pending)>1:raise ValueError('At most one predecessor expected')
    if not pipeline.pending:return dict(pending_block=None,future_done=None,device_ready=None)
    block,job,_=pipeline.pending[0]
    if isinstance(job,dict):raise ValueError('SP2 overlap future required')
    done=job.done()
    ready=bool(job.result()['ready'].query()) if done else False
    return dict(pending_block=block,future_done=done,device_ready=ready)

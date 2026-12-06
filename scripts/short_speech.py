"""Install the validated audio and export paths for one resident short-speech worker."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
from unittest.mock import patch

from scripts.baseline_comparison_config import write
from scripts.early_export_rgb import EarlyExportSession, PublishedChunks
from scripts.reuse_export_rgb import instrument
from src.audio_analysis.sox_window_drain import deferred_window


@contextmanager
def export_hooks():
    from scripts import hopper_resident_adapter as adapter, hopper_resident_encoder as encoder
    from src.audio_analysis.open_pcm import OpenPreparedPCM

    session = EarlyExportSession(lambda runtime: runtime.turn['data']['_baseline_comparison']['export_mode'] == 'published')
    transform = adapter.transform_tree
    install = adapter.install
    convert = encoder.PackedPayload.convert

    def capture(payload):
        pixels = convert(payload)
        session.capture(payload.block, pixels)
        return pixels

    def configure(generator, overlap, hooks):
        session.attach(generator)
        start = hooks['_h6_start']
        finish = hooks['_h6_finish']
        runtime = start.__self__

        def begin(index, data, cache):
            control = data['_baseline_comparison']
            mode = control['export_mode']
            if control['variant'] != 'B5' or mode not in ('serial', 'published'):
                raise ValueError('Short speech requires B5 with serial or published export')
            session.runtime = runtime
            session.begin('on')
            session.stats['handoff'] = mode
            if runtime.rank == 0:
                turn = runtime.coordinator.current
                turn.encode_after_publish = session.early
                if session.early:
                    turn.chunks = PublishedChunks(session.submit)
            return start(index, data, cache)

        def end(index):
            try:
                session.finish_turn()
                if runtime.rank == 0:
                    write(Path(runtime.turn['directory'])/'full-export.json', session.stats)
                return finish(index)
            finally:
                session.clear()

        return install(generator, overlap, dict(hooks, _reuse_rgb=session, _h6_start=begin, _h6_finish=end))

    window = deferred_window(OpenPreparedPCM.window, lambda: True)
    with ExitStack() as stack:
        stack.enter_context(patch.object(OpenPreparedPCM, 'window', window))
        stack.enter_context(patch.object(adapter, 'transform_tree', lambda tree: instrument(transform(tree))))
        stack.enter_context(patch.object(adapter, 'install', configure))
        stack.enter_context(patch.object(encoder.PackedPayload, 'convert', capture))
        try:
            yield
        finally:
            session.clear()

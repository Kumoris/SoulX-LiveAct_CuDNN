"""Reuse the resident segment writer's immutable RGB in the full-file export.

Keep the original full-file imageio codec and audio mux. Only repeated CPU
concatenation/normalization/conversion is removed. The existing bounded writer
is drained before consumption, so no new thread, queue or CUDA work is added.
"""
import ast
import copy
from contextlib import contextmanager
import hashlib
import inspect
import time

EXPORT_SOURCE_SHA = '46f8b924b6bfcaee6efc408037d72ac7a39c8ad19c41810752f0fff680fe070d'


class Session:
    def __init__(self):
        self.runtime = None
        self.mux = None
        self.trace = None
        self.blocks = []
        self.begin('off')

    def attach(self, generator):
        if hashlib.sha256(inspect.getsource(generator.export_to_video).encode()).hexdigest() != EXPORT_SOURCE_SHA:
            raise ValueError('Original full-file exporter changed')
        self.mux = generator.add_audio_to_video
        self.trace = generator._p7_trace

    def begin(self, mode):
        if mode not in ('off', 'on'):
            raise ValueError('Unknown RGB reuse mode')
        if self.blocks:
            raise RuntimeError('Previous turn still owns retained RGB')
        self.enabled = mode == 'on'
        self.stats = dict(mode=mode, calls=0, captured_blocks=0, captured_frames=0,
                          peak_retained_bytes=0, retained_bytes=0, reused_frames=0,
                          frame_limit=300, byte_limit=300*720*416*3, stages={})

    def capture(self, block, pixels):
        if not self.enabled: return
        import numpy as np
        if block < len(self.blocks):
            if self.blocks[block] is not pixels:
                raise ValueError('A segment changed its RGB buffer')
            return
        if (block != len(self.blocks) or pixels.dtype != np.uint8 or pixels.ndim != 4
                or tuple(pixels.shape[1:]) != (720, 416, 3) or not pixels.flags.c_contiguous):
            raise ValueError('Expected ordered packed 720x416 segment RGB')
        frames = self.stats['captured_frames'] + pixels.shape[0]
        size = self.stats['retained_bytes'] + pixels.nbytes
        if frames > self.stats['frame_limit'] or size > self.stats['byte_limit']:
            raise BufferError('Retained RGB exceeds the existing 15-second turn limit')
        self.blocks.append(pixels)  # Strong reference; neither consumer mutates it.
        self.stats.update(captured_blocks=len(self.blocks), captured_frames=frames,
                          retained_bytes=size, peak_retained_bytes=size)

    @contextmanager
    def span(self, stage):
        if stage == 'total':
            self.stats['calls'] += 1
            if self.stats['calls'] != 1:
                raise RuntimeError('Exactly one full export per completed turn')
        start = time.monotonic()
        try:
            yield
        finally:
            end = time.monotonic()
            self.stats['stages'][stage] = dict(start=start, end=end, seconds=end-start)

    def clear(self):
        self.blocks.clear()
        self.stats['retained_bytes'] = 0

    def export(self, target_frames, audio_path, out_path, fps):
        if not self.enabled or self.runtime is None or self.mux is None or fps != 20:
            raise RuntimeError('Attached 20 FPS resident RGB reuse required')
        # All blocks have already been offered by pipeline.flush. Reuse the
        # writer's existing timeout/error/close behavior, including cancellation.
        with self.span('segment_drain'):
            self.runtime.writer.close()
        if self.stats['captured_frames'] != target_frames:
            raise ValueError('Retained RGB does not match the actual EOS frame count')
        import imageio
        imageio.plugins.ffmpeg.get_exe()
        video_path = 'tmp.mp4'
        self.trace('video_encode_start')
        with self.span('encode'):
            with imageio.get_writer(video_path, fps=fps, quality=5.0,
                                    bitrate=None, macro_block_size=16) as writer:
                for block in self.blocks:
                    for frame in block:
                        writer.append_data(frame)
                        self.stats['reused_frames'] += 1
        self.trace('video_encode_done')
        self.clear()
        with self.span('mux'):
            self.mux(video_path, audio_path, out_path)
        self.trace('audio_mux_done')


def instrument(tree):
    """Keep the entire original export branch as the off path."""
    tree = copy.deepcopy(tree)
    count = 0
    def span(stage, body):
        node = ast.parse(f"with _reuse_rgb.span({stage!r}):\n    pass").body[0]
        node.body = body
        return node
    class Replace(ast.NodeTransformer):
        def visit_If(self, node):
            nonlocal count
            if ast.unparse(node.test) != 'rank == 0 and (not _h6_cancelled())':
                # Python AST versions differ only in redundant parentheses.
                if ast.unparse(node.test) != 'rank == 0 and not _h6_cancelled()':
                    return self.generic_visit(node)
            export = 'export_to_video(videos[:, ...].float().cpu().numpy(), video_path, fps=fps)'
            mux = 'add_audio_to_video(video_path, audio_path, out_path)'
            original = node.body
            if sum(ast.unparse(n) == export for n in original) != 1 or sum(ast.unparse(n) == mux for n in original) != 1:
                raise ValueError('Original final export/mux boundary changed')
            count += 1
            measured = [span('encode', [n]) if ast.unparse(n) == export else
                        span('mux', [n]) if ast.unparse(n) == mux else n for n in original]
            choice = ast.parse('if _reuse_rgb.enabled:\n    _reuse_rgb.export(target_frames, audio_path, out_path, fps)').body[0]
            choice.orelse = measured
            node.body = [span('total', [choice])]
            return node
    tree = ast.fix_missing_locations(Replace().visit(tree))
    if count != 1: raise ValueError('Expected one resident full export branch')
    return tree

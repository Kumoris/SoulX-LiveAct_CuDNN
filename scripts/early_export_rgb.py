"""Request-scoped early full-file encoding, sharing the existing packed segment RGB."""
from collections import deque
from contextlib import closing
import threading
import time

from scripts.reuse_export_rgb import Session


class PublishedChunks(list):
    """Expose the segment to readers before handing its RGB to the full encoder."""

    def __init__(self, handoff):
        super().__init__()
        self.handoff = handoff

    def append(self, chunk):
        super().append(chunk)
        self.handoff(chunk['block'])


def video_writer(path, fps):
    import imageio
    imageio.plugins.ffmpeg.get_exe()
    return imageio.get_writer(path, fps=fps, quality=5.0, bitrate=None, macro_block_size=16)


class EarlyExportSession(Session):
    def __init__(self, select, writer_factory=video_writer):
        self.select = select
        self.writer_factory = writer_factory
        self.thread = None
        super().__init__()

    def begin(self, mode):
        super().begin(mode)
        self.early = self.enabled and self.select(self.runtime)
        self.thread = None
        self.condition = threading.Condition()
        self.pending = deque()
        self.sealed = self.aborted = False
        self.failure = self.output_path = None
        self.stats.update(early_encode=self.early, blocks=[], queue_capacity=2, queue_peak=0,
                          queue_full_wait_seconds=0., queue_full_count=0)

    @property
    def turn(self):
        return self.runtime.coordinator.current

    def capture(self, block, pixels):
        count = len(self.blocks)
        super().capture(block, pixels)
        if len(self.blocks) == count:
            return
        self.stats['blocks'].append(dict(block=block, frames=len(pixels), rgb_ready=time.monotonic()))
        if not self.early:
            return
        # PackedPayload returns this very array to the segment writer as well.
        pixels.setflags(write=False)
        if not getattr(self.turn, 'encode_after_publish', False):
            self.submit(block)

    def submit(self, block):
        record = self.stats['blocks'][block]
        with self.condition:
            if self.aborted or 'handoff_at' in record:
                return
            if self.thread is None:
                self.thread = threading.Thread(target=self._background, name='full-mp4-encoder')
                self.thread.start()
            if len(self.pending) == self.stats['queue_capacity']:
                start = time.monotonic()
                self.stats['queue_full_count'] += 1
                self.condition.wait_for(lambda: self.aborted or len(self.pending) < self.stats['queue_capacity'])
                self.stats['queue_full_wait_seconds'] += time.monotonic() - start
            if not self.aborted:
                record['handoff_at'] = time.monotonic()
                self.pending.append((block, self.blocks[block]))
                self.stats['queue_peak'] = max(self.stats['queue_peak'], len(self.pending))
                self.condition.notify_all()

    def _queued(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.aborted or self.pending or self.sealed)
                if self.aborted or not self.pending:
                    return
                item = self.pending.popleft()
                self.condition.notify_all()
            yield item

    def _encode(self, ordered, fps):
        self.trace('video_encode_start')
        with self.span('encode'):
            # imageio's writer context skips close() when append_data raises.
            # Reap FFmpeg before reporting the failed request as terminal.
            with closing(self.writer_factory(str(self.turn.directory/'tmp.mp4'), fps)) as writer:
                for block, pixels in ordered:
                    for index, frame in enumerate(pixels):
                        writer.append_data(frame)
                        self.stats['reused_frames'] += 1
                        if index == 0:
                            self.stats['blocks'][block]['first_frame_written'] = time.monotonic()
                    self.stats['blocks'][block]['last_frame_written'] = time.monotonic()
        self.stats['encoder_closed'] = self.stats['stages']['encode']['end']
        self.trace('video_encode_done')

    def _abort(self):
        with self.condition:
            self.aborted = True
            self.pending.clear()
            self.condition.notify_all()

    def _background(self):
        try:
            self._encode(self._queued(), 20)
        except Exception as error:
            self.failure = f'{type(error).__name__}: {error}'
            self.stats['encode_error'] = self.failure
            self._abort()
            self.turn.cancel('Full MP4 encoder: ' + self.failure)

    def _join(self):
        if self.thread is not None:
            self.thread.join()
            self.thread = None

    def clear(self):
        self._abort()
        self._join()
        super().clear()

    def _cancelled(self):
        if not self.turn.queue.cancelled:
            return False
        self.runtime.cancelled = True
        self.runtime.cancel_reason = self.turn.queue.reason
        return True

    def finish_turn(self):
        if self.runtime.rank != 0 or not self.enabled:
            return
        if self._cancelled() or self.runtime.cancelled:
            self._abort()
            # The segment thread can still be inside capture on cancellation.
            self.runtime.writer.close()
            self.clear()
            if self.early:
                (self.turn.directory/'tmp.mp4').unlink(missing_ok=True)
                if self.output_path:
                    self.output_path.unlink(missing_ok=True)
        self.stats['encoder_thread_alive_at_finish'] = bool(self.thread and self.thread.is_alive())

    def export(self, target_frames, audio_path, out_path, fps):
        if not self.enabled or fps != 20:
            raise ValueError('20 FPS RGB reuse required')
        self.output_path = self.turn.directory/out_path
        with self.span('segment_drain'):
            self.runtime.writer.close()
        if self._cancelled():
            return
        try:
            if self.turn.eos_at is None or self.stats['captured_frames'] != target_frames:
                raise ValueError('Full export requires real EOS and the exact cropped frame count')
            if self.early:
                with self.condition:
                    self.sealed = True
                    self.condition.notify_all()
                self._join()
            else:
                self._encode(enumerate(self.blocks), fps)
            if self._cancelled():
                return
            if self.stats['reused_frames'] != target_frames:
                raise ValueError('Full encoder did not receive all EOS frames')
            self.clear()
            with self.span('mux'):
                self.mux(str(self.turn.directory/'tmp.mp4'), audio_path, out_path)
            self.trace('audio_mux_done')
            # A completed mux has written the trailer and returned successfully.
            with self.output_path.open('rb') as video:
                if not video.read(16):
                    raise OSError('Mux returned an empty MP4')
            self.stats['file_readable'] = time.monotonic()
        except Exception as error:
            if not self.early:
                raise
            self.stats['export_error'] = f'{type(error).__name__}: {error}'
            self.turn.cancel('Full MP4 export: ' + self.stats['export_error'])
            self._cancelled()

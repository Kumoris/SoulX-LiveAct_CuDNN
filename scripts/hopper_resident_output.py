"""Isolated H6 publication experiment; frozen GPU/DSP code stays unchanged."""
import json
import os
from pathlib import Path
import threading
import time

from scripts import hopper_resident_generate as resident


def rgb8(tensor, frames):
    """Keep the accepted BF16 arithmetic before casting to float32 and uint8."""
    import numpy as np
    pixels = ((tensor.permute(0, 2, 3, 4, 1)[0, :frames] + 1.0) / 2).float().numpy()
    return (pixels * 255).astype(np.uint8)


class PixelPayload:
    """Hold the completed, immutable CPU tensor until the encoder consumes it."""
    def __init__(self, tensor, row, timings, *, convert_now=False):
        if tensor.is_cuda:
            raise ValueError('Publication only accepts completed CPU tensors')
        self.tensor, self.frames = tensor, row['effective_frames']
        self.block, self.timings = row['block'], timings
        self.pixels = None
        if convert_now:
            self.convert()

    def convert(self):
        if self.pixels is None:
            started = time.perf_counter()
            self.pixels = rgb8(self.tensor, self.frames)
            self.timings.append(dict(block=self.block,
                conversion_seconds=time.perf_counter()-started,
                conversion_thread=threading.get_ident(), frames=self.frames))
            self.tensor = None
        return self.pixels

    @property
    def shape(self):
        return self.convert().shape

    def tobytes(self):
        return self.convert().tobytes()


class PublicationWriter(resident.ChunkWriter):
    """Only publication location changes; the exact H6 FFmpeg writer is reused."""
    mode = None

    def __init__(self, turn):
        if self.mode not in ('sync', 'async'):
            raise ValueError('Explicit sync/async publication mode required')
        self.owner = threading.get_ident()
        self.conversions, self.offers = [], []
        super().__init__(turn)

    def offer(self, tensor, row):
        if self.error is not None:
            raise RuntimeError('Chunk writer failed') from self.error
        if self.turn.queue.cancelled:
            return
        started = time.perf_counter()
        payload = PixelPayload(tensor, row, self.conversions, convert_now=self.mode == 'sync')
        queued = time.perf_counter()
        self.queue.put((row, payload), timeout=15)
        self.peak_pending = max(self.peak_pending, self.queue.qsize())
        self.offers.append(dict(block=row['block'],
            preparation_seconds=queued-started,
            queue_wait_seconds=time.perf_counter()-queued))

    def report(self):
        return dict(mode=self.mode, owner_thread=self.owner, encoder_thread=self.thread.ident,
            queue_capacity=2, peak_pending=self.peak_pending,
            conversions=list(self.conversions), offers=list(self.offers),
            decoder_math_changed=False, conversion_order_changed=False,
            retained_completed_cpu_tensor=True)


def main():
    mode = os.environ.get('LIVEACT_H6_PUBLICATION_MODE')
    if mode not in ('sync', 'async'):
        raise ValueError('Set LIVEACT_H6_PUBLICATION_MODE to sync or async')
    original_writer, original_finish = resident.ChunkWriter, resident.Runtime.finish
    PublicationWriter.mode = mode

    def finish(runtime, index):
        writer = runtime.writer
        directory = Path(runtime.turn['directory'])
        if writer is None:
            return original_finish(runtime, index)
        coordinator = runtime.coordinator
        original_commit = coordinator.finish_turn
        def commit(data):
            # Publish this evidence before the client observes terminal status.
            data['publication'] = writer.report()
            path = directory / f'resident-task-rank-{runtime.rank}.json'
            path.write_text(json.dumps(data, indent=2)+'\n')
            original_commit(data)
        coordinator.finish_turn = commit
        try:
            return original_finish(runtime, index)
        finally:
            coordinator.finish_turn = original_commit

    resident.ChunkWriter, resident.Runtime.finish = PublicationWriter, finish
    try:
        resident.main()
    finally:
        resident.ChunkWriter, resident.Runtime.finish = original_writer, original_finish


if __name__ == '__main__':
    main()

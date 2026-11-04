"""H6 exact RGB layout/serialization comparison within one resident worker."""
import os
import threading
import time

from scripts import hopper_resident_output as publication


class LayoutPayload(publication.PixelPayload):
    def __init__(self, tensor, row, timings, layouts, *, packed):
        self.layouts, self.packed = layouts, packed
        self.layout = None
        super().__init__(tensor, row, timings)

    def convert(self):
        pixels = super().convert()
        if self.layout is None:
            started = time.perf_counter()
            original_strides = pixels.strides
            if self.packed:
                import numpy as np
                self.pixels = pixels = np.ascontiguousarray(pixels)
            self.layout = dict(block=self.block, packed=self.packed,
                original_strides=list(original_strides), c_contiguous=bool(pixels.flags.c_contiguous),
                packing_seconds=time.perf_counter()-started, serialization_seconds=None,
                encoder_thread=threading.get_ident())
            self.layouts.append(self.layout)
        return self.pixels

    def tobytes(self):
        pixels = self.convert()
        started = time.perf_counter()
        # subprocess.run accepts a bytes-like input and owns it until the pipe
        # write completes; the ndarray stays strongly referenced by this item.
        value = memoryview(pixels).cast('B') if self.packed else pixels.tobytes()
        self.layout['serialization_seconds'] = time.perf_counter()-started
        return value


class LayoutWriter(publication.PublicationWriter):
    def __init__(self, turn):
        self.layouts = []
        selection = os.environ.get('LIVEACT_H6_LAYOUT', '')
        if selection not in ('compare', 'packed'):
            raise ValueError('Explicit private comparison or packed production selection required')
        self.packed = selection == 'packed' or not turn.id.startswith('baseline-')
        super().__init__(turn)

    def offer(self, tensor, row):
        if self.error is not None:
            raise RuntimeError('Chunk writer failed') from self.error
        if self.turn.queue.cancelled:return
        started=time.perf_counter()
        item=LayoutPayload(tensor,row,self.conversions,self.layouts,packed=self.packed)
        queued=time.perf_counter()
        self.queue.put((row,item),timeout=15)
        self.peak_pending=max(self.peak_pending,self.queue.qsize())
        self.offers.append(dict(block=row['block'],preparation_seconds=queued-started,
            queue_wait_seconds=time.perf_counter()-queued))

    def report(self):
        return dict(super().report(),layout='packed' if self.packed else 'strided',
                    packing_and_serialization=list(self.layouts))


def main():
    from scripts import hopper_resident_generate as resident
    original_writer,original_start=publication.PublicationWriter,resident.Runtime.start
    def start(runtime,index,data,cache):
        original_start(runtime,index,data,cache)
        # Identical for baseline and candidate: reclaim only unused blocks at
        # an already synchronized turn boundary, before constructing new streams.
        runtime.generator.torch.cuda.empty_cache()
    publication.PublicationWriter,resident.Runtime.start=LayoutWriter,start
    try:
        publication.main()
    finally:
        publication.PublicationWriter,resident.Runtime.start=original_writer,original_start


if __name__=='__main__':main()

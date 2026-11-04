"""Bounded FFmpeg filter threads and exact packed RGB for resident output.

The model, audio conditioning, codec settings, chunk boundaries and full-file
export are unchanged. Comparison mode keeps the original layout as a control.
"""
import json
import os
import subprocess
import threading
import time

from scripts import hopper_resident_layout as layout


def packed_rgb8(tensor, frames):
    """Pack BF16 using Torch before conversion; preserve both BF16 roundings."""
    import numpy as np
    pixels = tensor.permute(0, 2, 3, 4, 1)[0, :frames].contiguous()
    pixels = ((pixels + 1.0) / 2).float().numpy()
    return (pixels * 255).astype(np.uint8)


class PackedPayload(layout.LayoutPayload):
    def convert(self):
        if self.pixels is None:
            started = time.perf_counter()
            self.pixels = packed_rgb8(self.tensor, self.frames)
            self.timings.append(dict(block=self.block,
                conversion_seconds=time.perf_counter()-started,
                conversion_thread=threading.get_ident(), frames=self.frames))
            self.tensor = None
        return super().convert()


def encoder_command(turn, row, shape, destination, *, bounded):
    frames, height, width, channels = shape
    if channels != 3:
        raise ValueError('RGB24 chunks require three channels')
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-y']
    if bounded:
        command += ['-filter_threads', '1', '-filter_complex_threads', '1']
    return command + [
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', '20', '-i', 'pipe:0',
        '-f', 's16le', '-ar', '16000', '-ac', '1', '-ss', str(row['pts_start_seconds']),
        '-t', str(frames/20), '-i', str(turn.directory/'audio.pcm'),
        '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'libx264', '-threads', '2',
        '-preset', 'veryfast', '-crf', '23', '-pix_fmt', 'yuv420p', '-bf', '0',
        '-c:a', 'aac', '-movflags', '+faststart', str(destination)]


class EncoderWriter(layout.LayoutWriter):
    def __init__(self, turn):
        selection = os.environ.get('LIVEACT_H6_ENCODER', 'optimized')
        if selection not in ('compare', 'baseline', 'threads', 'optimized'):
            raise ValueError('Unknown resident encoder selection')
        self.encoder_mode = (next((m for m in ('baseline', 'threads') if turn.id.startswith(m+'-')), 'optimized')
                             if selection == 'compare' else selection)
        self.encodes = []
        super().__init__(turn)

    def offer(self, tensor, row):
        if self.encoder_mode != 'optimized':
            return super().offer(tensor, row)
        if self.error is not None:
            raise RuntimeError('Chunk writer failed') from self.error
        if self.turn.queue.cancelled:
            return
        started = time.perf_counter()
        payload = PackedPayload(tensor, row, self.conversions, self.layouts, packed=True)
        queued = time.perf_counter()
        self.queue.put((row, payload), timeout=15)
        self.peak_pending = max(self.peak_pending, self.queue.qsize())
        self.offers.append(dict(block=row['block'], preparation_seconds=queued-started,
                                queue_wait_seconds=time.perf_counter()-queued))

    def run(self):
        try:
            while True:
                item = self.queue.get()
                if item is None:
                    return
                if self.turn.queue.cancelled:
                    continue
                row, pixels = item
                taken = time.monotonic()
                shape = pixels.shape
                payload = pixels.tobytes()
                converted = time.monotonic()
                destination = self.turn.directory/f"chunk-{row['block']:03d}.mp4"
                command = encoder_command(self.turn, row, shape, destination,
                                           bounded=self.encoder_mode != 'baseline')
                with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE) as process:
                    spawned = time.monotonic()
                    try:
                        stdout, stderr = process.communicate(input=payload, timeout=30)
                    except BaseException:
                        process.kill()
                        process.communicate()
                        raise
                    if process.returncode:
                        raise subprocess.CalledProcessError(process.returncode, command, stdout, stderr)
                encoded = time.monotonic()
                self.encodes.append(dict(block=row['block'], mode=self.encoder_mode,
                    queue_seconds=taken-row['completed_at'], rgb_seconds=converted-taken,
                    spawn_seconds=spawned-converted, encode_seconds=encoded-spawned,
                    cpu_to_encoded_seconds=encoded-row['completed_at']))
                if self.turn.queue.cancelled:
                    continue
                result = dict(block=row['block'], frames=shape[0], start_pts=row['pts_start_seconds'],
                    end_pts=row['pts_end_seconds'], cpu_ready_at=row['completed_at'],
                    readable_at=encoded, path=str(destination), turn_id=self.turn.id,
                    input_snapshot=row['input_snapshot'])
                self.turn.chunks.append(result)
                with (self.turn.directory/'chunks.jsonl').open('a') as stream:
                    stream.write(json.dumps(result)+'\n')
        except BaseException as error:
            self.error = error

    def report(self):
        return dict(super().report(), encoder_mode=self.encoder_mode, encodes=list(self.encodes),
                    codec_settings_changed=False, bounded_filter_threads=self.encoder_mode != 'baseline')


def main():
    original = layout.LayoutWriter
    layout.LayoutWriter = EncoderWriter
    try:
        layout.main()
    finally:
        layout.LayoutWriter = original


if __name__ == '__main__':
    main()

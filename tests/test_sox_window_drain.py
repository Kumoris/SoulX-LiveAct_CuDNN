"""Actual SoX: exact windows/prefixes, paced input, EOS and delayed output."""
import shutil
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from src.audio_analysis.open_pcm import OpenPCMQueue, OpenPreparedPCM, TurnCancelled
from src.audio_analysis.pcm_packet_granularity import read_100ms
from src.audio_analysis.sox_window_drain import deferred_window, window_drain_wait
from src.audio_analysis.streaming_pcm import StreamingTempoPCM
from video_timing import required_blocks, target_frame_count

SOX = shutil.which('sox')
BASE = OpenPreparedPCM.window


def collect(pcm, enabled, *, paced=False, wire_samples=1600):
    queue = OpenPCMQueue(timeout=5)
    queue.p0_packet_samples = 1600
    queue.read_packet = lambda: read_100ms(queue)
    source = OpenPreparedPCM(queue, fps=20, sox=SOX)
    errors = []
    def feed():
        try:
            start = time.monotonic()
            for i in range(0, len(pcm), wire_samples * 2):
                if paced:
                    time.sleep(max(0, start + i / 32000 - time.monotonic()))
                queue.push(pcm[i:i + wire_samples * 2])
            queue.finish()
        except BaseException as error:
            errors.append(error)
    producer = threading.Thread(target=feed)
    producer.start()
    values = []
    try:
        method = deferred_window(BASE, lambda: enabled)
        for block in range(required_blocks(target_frame_count(len(pcm) / 32000, 20))):
            window, value, meta = method(source, max(0, (block - 1) * 32), 21 + block * 32,
                history_seconds=4, extra_lookahead_seconds=.5)
            # First-output observation is startup/scheduling dependent even
            # between two baseline runs; it is not a window input boundary.
            keys = ('input_samples_received', 'prepared_samples_emitted', 'source_eof_received',
                    'buffer_start_sample', 'retained_prepared_samples')
            values.append((window, value.tobytes(), {k: meta[k] for k in keys}))
        if not source.source_eof or queue.report()['pending_samples']:
            raise AssertionError('EOS or input drain failure')
    finally:
        queue.cancel(); producer.join(timeout=6); source.close()
    if producer.is_alive() or errors:
        raise AssertionError(errors or 'Producer did not stop')
    return values


class SoxWindowDrainTests(unittest.TestCase):
    def test_silence_restart_and_partial_eos_exact(self):
        tone = (8000 * np.sin(2*np.pi*220*np.arange(32000)/16000)).astype('<i2').tobytes()
        for pcm in (bytes(96000), tone + bytes(32000) + tone):
            self.assertEqual(collect(pcm, False), collect(pcm, True))
        rng = np.random.default_rng(42)
        pcm = rng.integers(-15000, 15000, 128123, dtype=np.int16).tobytes()
        for samples in (8000, 8007, 32117, 128123):
            with self.subTest(samples=samples):
                self.assertEqual(collect(pcm[:samples*2], False, wire_samples=113),
                                 collect(pcm[:samples*2], True, wire_samples=113))

    def test_paced_prefixes_match_unpaced_and_baseline(self):
        t = np.arange(64007) / 16000
        pcm = (8000 * np.sin(2*np.pi*220*t)).astype('<i2').tobytes()
        expected = collect(pcm, False)
        self.assertEqual(expected, collect(pcm, False, paced=True))
        self.assertEqual(expected, collect(pcm, True, paced=True))

    def test_wait_only_deferred_when_no_window_completion_possible(self):
        from types import SimpleNamespace
        source = SimpleNamespace(fps=20, preparer=SimpleNamespace(factor=1.25),
                                 source_samples=3199, first_output_input_sample=3200)
        self.assertEqual(window_drain_wait(source, 2560, True), 0)
        source.source_samples = 3200
        self.assertEqual(window_drain_wait(source, 2560, True), .01)
        source.source_samples = 1000
        source.first_output_input_sample = None
        self.assertEqual(window_drain_wait(source, 2560, True), .01)
        source.fps = 25
        self.assertEqual(window_drain_wait(source, 2560, False), .01)
        with self.assertRaises(ValueError): window_drain_wait(source, 2560, True)

    def test_missing_eos_and_cancellation_keep_cleanup(self):
        for cancel in (False, True):
            queue = OpenPCMQueue(timeout=.05)
            queue.push(bytes(6400)); queue.push(bytes(6400)); queue.push(bytes(3200))
            source = OpenPreparedPCM(queue, fps=20, sox=SOX)
            if cancel: queue.cancel('test cancellation')
            try:
                with self.assertRaises(TurnCancelled):
                    deferred_window(BASE, lambda: True)(source, 0, 21,
                        history_seconds=4, extra_lookahead_seconds=.5)
            finally:
                source.close()
            self.assertIsNotNone(source.preparer.process.poll())

    def test_short_packet_writes_do_not_skip_boundary_drain(self):
        # Slow actual SoX delivery, retaining the original complete 10 ms wait
        # at each potentially sufficient input prefix.
        original = StreamingTempoPCM._read
        def slow_read(stream):
            result = original(stream)
            time.sleep(.001)
            return result
        pcm = np.random.default_rng(1).integers(-20000, 20000, 64001, dtype=np.int16).tobytes()
        baseline = collect(pcm, False)
        with patch.object(StreamingTempoPCM, '_read', slow_read):
            self.assertEqual(baseline, collect(pcm, True))


if __name__ == '__main__': unittest.main()

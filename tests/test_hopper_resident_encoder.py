"""Exact pixel/codec preservation and cancellation for the output candidate."""
import hashlib
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts.hopper_resident_encoder import EncoderWriter, packed_rgb8
from scripts.hopper_resident_layout import LayoutWriter
from scripts.hopper_resident_output import rgb8
from tests.media_fixtures import row, tensor, turn


class EncoderTests(unittest.TestCase):
    def test_all_bf16_pixel_values_and_noncontiguous_crop_are_exact(self):
        values = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        values = values[torch.isfinite(values) & (values.abs() <= 1)]
        values = torch.cat([values, torch.zeros((-values.numel()) % 3, dtype=torch.bfloat16)])
        source = values.reshape(1, 3, 1, 1, -1)
        np.testing.assert_array_equal(packed_rgb8(source, 1), rgb8(source, 1))
        source = tensor()[:, :, :, ::2, 1::2]
        actual = packed_rgb8(source, 17)
        self.assertTrue(actual.flags.c_contiguous)
        np.testing.assert_array_equal(actual, rgb8(source, 17))

    def test_real_ffmpeg_chunks_are_identical_at_actual_geometry(self):
        # Deterministic low-frequency pixels at the real 416x720 geometry.
        plane = torch.linspace(-1, 1, 720*416).reshape(1, 1, 1, 720, 416)
        value = plane.expand(1, 3, 21, 720, 416).to(torch.bfloat16)
        hashes = []
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                'LIVEACT_H6_LAYOUT':'packed', 'LIVEACT_H6_ENCODER':'compare'}):
            for name in ('original', 'baseline-1', 'threads-1', 'optimized-1'):
                case = turn(Path(directory)/name); case.id = name
                LayoutWriter.mode = EncoderWriter.mode = 'async'
                writer = LayoutWriter(case) if name == 'original' else EncoderWriter(case)
                writer.offer(value, row()); writer.close()
                hashes.append(hashlib.sha256((case.directory/'chunk-000.mp4').read_bytes()).hexdigest())
                self.assertEqual([(x['frames'], x['start_pts'], x['end_pts']) for x in case.chunks], [(21,0,1.05)])
            self.assertEqual(len(set(hashes)), 1)

    def test_cancel_during_encoding_never_publishes_the_finished_chunk(self):
        entered, release = threading.Event(), threading.Event()
        import scripts.hopper_resident_encoder as module
        original = module.subprocess.Popen
        def delayed(*args, **kwargs):
            entered.set()
            if not release.wait(5):
                raise TimeoutError('Test release timed out')
            return original(*args, **kwargs)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                'LIVEACT_H6_LAYOUT':'packed', 'LIVEACT_H6_ENCODER':'optimized'}):
            case = turn(Path(directory)/'cancel')
            EncoderWriter.mode = 'async'
            with patch.object(module.subprocess, 'Popen', delayed):
                writer = EncoderWriter(case)
                try:
                    writer.offer(tensor(), row()); self.assertTrue(entered.wait(3))
                    case.queue.cancelled = True; release.set(); writer.close()
                    self.assertEqual(case.chunks, [])
                    self.assertFalse(writer.thread.is_alive())
                finally:
                    release.set()
                    if writer.thread.is_alive(): writer.close()


if __name__ == '__main__':
    unittest.main()

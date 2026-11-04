import unittest
from video_timing import required_blocks, target_frame_count

class VideoTimingTest(unittest.TestCase):
    def test_minimum_blocks_cover_every_frame_including_short_first_block(self):
        for seconds, frames, blocks in [(0.5, 10, 1), (1, 20, 1), (1.05, 21, 1),
                                        (1.1, 22, 2), (1.5, 30, 2), (2.65, 53, 2),
                                        (2.66, 54, 3), (5, 100, 4), (10, 200, 7)]:
            with self.subTest(seconds=seconds):
                self.assertEqual(target_frame_count(seconds, 20), frames)
                self.assertEqual(required_blocks(frames), blocks)
                self.assertGreaterEqual(21 + 32 * (blocks - 1), frames)
                if blocks > 1:
                    self.assertLess(21 + 32 * (blocks - 2), frames)

    def test_invalid_timing(self):
        for seconds in (0, -1, float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                target_frame_count(seconds, 20)

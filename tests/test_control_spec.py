"""P8 control intervals must resolve identically before GPU work starts."""

import unittest

from control_spec import (active_edit, block_count_for_audio, block_frame_bounds,
                          conditioning_prompt, effective_schedule, normalize_case, normalize_edits,
                          seconds_to_blocks)


class ControlSpecTest(unittest.TestCase):
    def test_second_boundaries_map_to_complete_video_blocks(self):
        self.assertEqual(block_count_for_audio(5, 20), 4)
        self.assertEqual([block_frame_bounds(i, 100) for i in range(4)],
                         [(0, 21), (21, 53), (53, 85), (85, 100)])
        self.assertEqual(seconds_to_blocks(0, 1.05, fps=20, audio_seconds=5), (0, 0))
        self.assertEqual(seconds_to_blocks(1.05, 2.65, fps=20, audio_seconds=5), (1, 1))
        self.assertEqual(seconds_to_blocks(1.0, 2.7, fps=20, audio_seconds=5), (0, 2))
        self.assertEqual(seconds_to_blocks(4.25, 5, fps=20, audio_seconds=5), (3, 3))

    def test_later_edit_wins_overlapping_closed_intervals(self):
        edits = normalize_edits([
            {"start_block": 0, "end_block": 2, "prompt": "点头", "type": "action"},
            {"start_block": 1, "end_block": 1, "prompt": "惊讶", "type": "emotion"},
        ], block_count=4)
        self.assertEqual([x["prompt"] for x in effective_schedule(
            edits, block_count=4, main_prompt="说话")], ["点头", "惊讶", "点头", "说话"])
        self.assertEqual(active_edit(edits, 1)["type"], "emotion")

    def test_web_seconds_and_legacy_blocks_normalize_to_same_schedule(self):
        by_seconds = normalize_edits([
            {"start_seconds": 1.05, "end_seconds": 2.65,
             "prompt": "抬手", "type": "action"}], block_count=4, fps=20, audio_seconds=5)
        by_blocks = normalize_edits([
            {"start_block": 1, "end_block": 1, "prompt": "抬手", "type": "action"}],
            block_count=4)
        self.assertEqual(by_seconds, by_blocks)
        legacy = normalize_case({"cond_image": "portrait.png", "cond_audio": "voice.wav",
                                 "prompt": "说话", "edit_prompt": {"[1, 1]": "抬手"}}, block_count=4)
        self.assertEqual(legacy["edits"][0]["start_block"], 1)
        self.assertEqual(legacy["edits"][0]["end_block"], 1)

    def test_persistent_condition_stays_active_during_action_and_emotion(self):
        case = normalize_case({
            "reference_image": "portrait.png", "audio": "voice.wav",
            "main_prompt": "自然说话", "persistent_prompt": "右手保持在脸旁",
            "edits": [
                {"start_block": 1, "end_block": 1, "prompt": "小幅挥手", "type": "action"},
                {"start_block": 2, "end_block": 2, "prompt": "逐渐微笑", "type": "emotion"},
            ],
        }, block_count=4)
        self.assertEqual([entry["prompt"] for entry in effective_schedule(
            case["edits"], block_count=4, main_prompt=case["main_prompt"],
            persistent_prompt=case["persistent_prompt"])], [
                "自然说话，右手保持在脸旁",
                "自然说话，右手保持在脸旁，小幅挥手",
                "自然说话，右手保持在脸旁，逐渐微笑",
                "自然说话，右手保持在脸旁",
            ])
        self.assertEqual(conditioning_prompt("自然说话", "小幅挥手"), "小幅挥手")
        with self.assertRaises(ValueError):
            normalize_case({"reference_image": "portrait.png", "audio": "voice.wav",
                            "main_prompt": "说话", "persistent_prompt": "手" * 1999,
                            "edits": []})

    def test_invalid_and_out_of_range_edits_rejected(self):
        bad = [
            [{"start_block": 0, "end_block": 4, "prompt": "动作"}],
            [{"start_block": True, "end_block": 1, "prompt": "动作"}],
            [{"start_block": 1, "end_block": 0, "prompt": "动作"}],
            [{"start_block": 0, "end_block": 1, "prompt": " "}],
            [{"start_block": 0, "end_block": 1, "prompt": "动作", "type": "pose"}],
            [{"start_block": 0, "end_block": 1, "prompt": "动作", "type": []}],
        ]
        for item in bad:
            with self.subTest(item=item), self.assertRaises(ValueError):
                normalize_edits(item, block_count=4)
        with self.assertRaises(ValueError):
            normalize_edits([{"start_seconds": 4.5, "end_seconds": 5.5,
                              "prompt": "动作"}], block_count=4, fps=20, audio_seconds=5)
        with self.assertRaises(ValueError):
            normalize_edits([{"start_block": 0, "end_block": 0,
                              "prompt": "动作"}] * 9, block_count=4)


if __name__ == "__main__":
    unittest.main()

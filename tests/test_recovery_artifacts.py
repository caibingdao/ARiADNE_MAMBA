import json
import os
import tempfile
import unittest

import imageio.v2 as imageio
import numpy as np

from recovery_artifacts import TriggeredRecoveryArtifactRecorder


class TriggeredRecoveryArtifactRecorderTest(unittest.TestCase):
    def build_recorder(self, directory):
        return TriggeredRecoveryArtifactRecorder(
            episode_id=42,
            map_origin=(-2.0, -2.0),
            cell_size=1.0,
            output_root=directory,
            enabled=True,
            gif_duration=0.01,
        )

    @staticmethod
    def event():
        return {
            "episode_id": 42,
            "trigger_index": 1,
            "trigger_step": 1,
            "trigger_position": [0.0, 0.0],
            "escape_target": [1.0, 1.0],
            "target_node": [1.0, 1.0],
            "target_type": "frontier",
            "trigger_source": "point_repeat",
            "target_reached": True,
            "retrigger_within_20_steps": False,
            "retrigger_within_30_steps": True,
        }

    @staticmethod
    def metrics():
        return {
            "episode_id": 42,
            "success": True,
            "explored_rate": 0.8,
            "travel_dist": 12.0,
            "episode_steps": 2,
            "recovery_steps": 1,
        }

    def test_non_triggered_episode_writes_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = self.build_recorder(directory)
            recorder.capture(
                np.full((8, 8), 127),
                [0.0, 0.0],
                0.1,
                0.0,
            )
            result = recorder.save([], [], [], self.metrics())
            self.assertIsNone(result)
            self.assertEqual(os.listdir(directory), [])

    def test_triggered_episode_archives_gif_json_and_final_image(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = self.build_recorder(directory)
            for index in range(3):
                belief = np.full((8, 8), 127, dtype=np.uint8)
                belief[2:6, :index + 3] = 255
                recorder.capture(
                    belief,
                    [float(index), 0.0],
                    0.2 + index * 0.1,
                    float(index),
                )
            paths = recorder.save(
                recovery_events=[self.event()],
                recovery_diagnostics=[{
                    "step": 0,
                    "action_source": "sac",
                }, {
                    "step": 1,
                    "action_source": "recovery",
                }],
                recovery_action_flags=[False, True],
                episode_metrics=self.metrics(),
            )

            for key in (
                "gif",
                "final_png",
                "events",
                "diagnostics",
                "summary",
            ):
                self.assertTrue(os.path.isfile(paths[key]), key)
            with open(paths["summary"], encoding="utf-8") as summary_file:
                summary = json.load(summary_file)
            self.assertEqual(summary["trigger_count"], 1)
            self.assertEqual(summary["target_type_counts"], {"frontier": 1})
            self.assertEqual(
                summary["trigger_source_counts"],
                {"point_repeat": 1},
            )
            self.assertEqual(summary["retrigger_within_30_count"], 1)
            self.assertEqual(summary["frame_count"], 3)
            self.assertEqual(summary["recovery_action_count"], 1)
            self.assertEqual(
                summary["action_source_counts"],
                {"recovery": 1, "sac": 1},
            )
            reader = imageio.get_reader(paths["gif"])
            try:
                self.assertEqual(reader.get_length(), 3)
            finally:
                reader.close()

    def test_reset_discards_buffered_non_trigger_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = self.build_recorder(directory)
            recorder.capture(np.zeros((4, 4)), [0, 0], 0.0, 0.0)
            recorder.reset()
            self.assertEqual(recorder.frames, [])


if __name__ == "__main__":
    unittest.main()

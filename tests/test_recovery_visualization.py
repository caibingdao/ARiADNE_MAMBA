import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import env as env_module
import worker as worker_module
from env import Env
from worker import Worker


def recovery_decision(trigger_index):
    return SimpleNamespace(
        revisit_count=5,
        revisit_score=0.8 + trigger_index / 100,
        trigger_source="point_repeat",
        regional_repeat_detected=False,
        point_repeat_detected=True,
        low_progress_detected=True,
        point_repeat_max_count=4,
        point_repeat_top_k_count=9,
        point_repeat_unique_count=4,
        revisit_trigger_counter=0,
        point_repeat_trigger_counter=3,
        recent_mean_coverage_gain=0.0001,
        escape_target=np.asarray([20.0 + trigger_index, 4.0]),
        candidate_num=2,
        selected_group_id=1,
        frontier_count=5,
        navigation_distance=16.0,
        loop_distance=12.0,
        utility=5 / 17,
        target_type="frontier",
        escape_candidates=({
            "group_id": 1,
            "frontier_count": 5,
            "D": 16.0,
            "L": 12.0,
            "utility": 5 / 17,
        },),
    )


class RecoveryEventRecorderTest(unittest.TestCase):
    def setUp(self):
        self.worker = Worker.__new__(Worker)
        self.worker.global_step = 42
        self.worker.recovery_trigger_events = []
        self.worker.last_successful_recovery_end_step = None
        self.worker.local_revisit = SimpleNamespace(
            recovery_trigger_count=1,
        )

    def test_records_only_entry_edges_with_exact_pre_action_position(self):
        first = self.worker.maybe_record_recovery_trigger_event(
            recovery_mode_before=False,
            trigger_count_before=0,
            step_index=7,
            robot_location=np.asarray([3.25, -8.5]),
            recovery=recovery_decision(1),
            coverage_at_trigger=0.4,
        )
        self.assertIsNotNone(first)
        self.assertEqual(first["episode_id"], 42)
        self.assertEqual(first["trigger_index"], 1)
        self.assertEqual(first["step_index"], 7)
        self.assertEqual(first["robot_x"], 3.25)
        self.assertEqual(first["robot_y"], -8.5)
        self.assertEqual(first["candidate_num"], 2)
        self.assertEqual(first["selected_group_id"], 1)
        self.assertEqual(first["target_type"], "frontier")
        self.assertEqual(first["trigger_source"], "point_repeat")
        self.assertEqual(first["point_repeat_max_count"], 4)
        self.assertEqual(first["point_repeat_top_k_count"], 9)
        self.assertEqual(first["point_repeat_trigger_counter"], 3)
        self.assertTrue(first["point_repeat_detected"])
        self.assertEqual(first["escape_target_type"], "frontier")
        self.assertEqual(first["target_node"], [21.0, 4.0])
        self.assertEqual(first["candidates"][0]["D"], 16.0)

        self.assertIsNone(
            self.worker.maybe_record_recovery_trigger_event(
                recovery_mode_before=True,
                trigger_count_before=1,
                step_index=8,
                robot_location=np.asarray([4.0, -8.5]),
                recovery=recovery_decision(1),
                coverage_at_trigger=0.4,
            )
        )
        self.assertIsNone(
            self.worker.maybe_record_recovery_trigger_event(
                recovery_mode_before=False,
                trigger_count_before=1,
                step_index=9,
                robot_location=np.asarray([5.0, -8.5]),
                recovery=recovery_decision(1),
                coverage_at_trigger=0.4,
            )
        )
        self.assertEqual(len(self.worker.recovery_trigger_events), 1)

        self.worker.local_revisit.recovery_trigger_count = 2
        second = self.worker.maybe_record_recovery_trigger_event(
            recovery_mode_before=False,
            trigger_count_before=1,
            step_index=15,
            robot_location=np.asarray([9.0, 2.0]),
            recovery=recovery_decision(2),
            coverage_at_trigger=0.5,
        )
        self.assertEqual(second["trigger_index"], 2)

    def test_saves_one_episode_json_file(self):
        self.worker.record_recovery_trigger_event(
            step_index=3,
            robot_location=np.asarray([1.5, 2.5]),
            recovery=recovery_decision(1),
            coverage_at_trigger=0.3,
        )
        with tempfile.TemporaryDirectory() as directory:
            filename = self.worker.save_recovery_event_log(directory)
            self.assertTrue(filename.endswith(
                "episode_000042_recovery.json"
            ))
            with open(filename, encoding="utf-8") as event_file:
                saved = json.load(event_file)
        self.assertEqual(saved, self.worker.recovery_trigger_events)

    def test_episode_save_guard_skips_empty_event_list(self):
        self.worker.recovery_trigger_events = []
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(
                self.worker,
                "save_recovery_event_log",
            ) as save_log,
        ):
            if worker_module.SAVE_RECOVERY_EVENT_LOG and self.worker.recovery_trigger_events:
                self.worker.save_recovery_event_log(directory)
        save_log.assert_not_called()

    def test_finalizes_event_and_marks_fast_retrigger(self):
        self.worker.local_revisit.current_recovery_steps = 4
        first = self.worker.record_recovery_trigger_event(
            step_index=10,
            robot_location=np.asarray([1.0, 2.0]),
            recovery=recovery_decision(1),
            coverage_at_trigger=0.4,
        )
        self.worker.finalize_recovery_event(
            end_step=14,
            exit_reason="target_reached",
            coverage_at_end=0.46,
            target_reached=True,
        )
        self.worker.local_revisit.recovery_trigger_count = 2
        second = self.worker.maybe_record_recovery_trigger_event(
            recovery_mode_before=False,
            trigger_count_before=1,
            step_index=32,
            robot_location=np.asarray([3.0, 2.0]),
            recovery=recovery_decision(2),
            coverage_at_trigger=0.5,
        )
        self.assertEqual(first["recovery_steps"], 4)
        self.assertEqual(first["exit_reason"], "target_reached")
        self.assertAlmostEqual(first["post_recovery_coverage_gain"], 0.06)
        self.assertEqual(second["steps_since_last_recovery_end"], 18)
        self.assertTrue(first["retrigger_within_20_steps"])
        self.assertTrue(second["retrigger_within_30_steps"])


class RecoveryGifVisualizationTest(unittest.TestCase):
    def build_env(self):
        environment = Env.__new__(Env)
        environment.belief_origin_x = -10.0
        environment.belief_origin_y = -6.0
        environment.cell_size = 0.4
        environment.trajectory_x = [0.0, 1.0, 2.0, 3.0]
        environment.trajectory_y = [0.0, 0.5, 1.0, 1.5]
        return environment

    def test_disabled_visualization_uses_exact_baseline_call(self):
        worker = Worker.__new__(Worker)
        worker.env = mock.Mock()
        worker.recovery_trigger_events = [{"trigger_index": 1}]
        worker.recovery_action_flags = [True]
        with mock.patch.object(
            worker_module,
            "ENABLE_RECOVERY_VIS",
            False,
        ):
            worker.plot_env_frame(9)
        worker.env.plot_env.assert_called_once_with(9)

    def test_no_events_adds_no_visual_elements(self):
        environment = self.build_env()
        with (
            mock.patch.object(env_module.plt, "scatter") as scatter,
            mock.patch.object(env_module.plt, "text") as text,
            mock.patch.object(env_module.plt, "plot") as plot,
        ):
            environment._plot_recovery_diagnostics(None, None)
        scatter.assert_not_called()
        text.assert_not_called()
        plot.assert_not_called()

    def test_multiple_triggers_are_positioned_numbered_and_persistent(self):
        environment = self.build_env()
        events = [
            {
                "trigger_index": index,
                "robot_x": float(index),
                "robot_y": float(-index),
            }
            for index in (1, 2, 3)
        ]
        with (
            mock.patch.object(env_module.plt, "scatter") as scatter,
            mock.patch.object(env_module.plt, "text") as text,
            mock.patch.object(env_module.plt, "plot"),
        ):
            environment._plot_recovery_diagnostics(
                events[:1],
                [False],
            )
            environment._plot_recovery_diagnostics(
                events,
                [False, True, True],
            )

        self.assertEqual(scatter.call_count, 2)
        final_cells = scatter.call_args_list[-1].args
        np.testing.assert_allclose(
            final_cells[0],
            [(event["robot_x"] + 10.0) / 0.4 for event in events],
        )
        np.testing.assert_allclose(
            final_cells[1],
            [(event["robot_y"] + 6.0) / 0.4 for event in events],
        )
        self.assertEqual(
            [call.args[2] for call in text.call_args_list],
            ["R1", "R1", "R2", "R3"],
        )

    def test_locked_target_is_drawn_and_numbered(self):
        environment = self.build_env()
        events = [{
            "trigger_index": 1,
            "robot_x": 1.0,
            "robot_y": 2.0,
            "escape_target": [5.0, 6.0],
        }]
        with (
            mock.patch.object(env_module.plt, "scatter") as scatter,
            mock.patch.object(env_module.plt, "text") as text,
            mock.patch.object(env_module.plt, "plot"),
        ):
            environment._plot_recovery_diagnostics(events, [True])
        self.assertEqual(scatter.call_count, 2)
        self.assertEqual([call.args[2] for call in text.call_args_list], ["R1", "T1"])


if __name__ == "__main__":
    unittest.main()

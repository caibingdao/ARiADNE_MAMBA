import unittest
from types import SimpleNamespace

import numpy as np

from local_revisit_recovery import LocalRevisitDetector


class FakeNodeStore:
    def __init__(self, nodes):
        self.nodes = nodes

    def __iter__(self):
        return iter(self.nodes.values())

    def find(self, coords):
        return self.nodes.get(tuple(coords))


class LineGraph:
    def __init__(self, length):
        self.unreachable_target = None
        self.fail_path_planning = False
        nodes = {}
        for index in range(length):
            coords = (float(index), 0.0)
            neighbors = {coords}
            if index > 0:
                neighbors.add((float(index - 1), 0.0))
            if index + 1 < length:
                neighbors.add((float(index + 1), 0.0))
            nodes[coords] = SimpleNamespace(
                data=SimpleNamespace(
                    coords=np.asarray(coords),
                    neighbor_set=neighbors,
                )
            )
        self.nodes_dict = FakeNodeStore(nodes)

    def check_node_exist_in_dict(self, coords):
        return self.nodes_dict.find(coords)

    def Dijkstra(self, start, boundary=None):
        start = tuple(start)
        distances = {
            coords: abs(coords[0] - start[0])
            for coords in self.nodes_dict.nodes
        }
        previous = {}
        for coords in self.nodes_dict.nodes:
            if coords == start:
                previous[coords] = None
            elif coords[0] < start[0]:
                previous[coords] = (coords[0] + 1.0, 0.0)
            else:
                previous[coords] = (coords[0] - 1.0, 0.0)
        if boundary is not None:
            distances = {
                coords: distance if distance <= boundary else 1e8
                for coords, distance in distances.items()
            }
        if self.unreachable_target is not None:
            distances[tuple(self.unreachable_target)] = 1e8
        return distances, previous

    def get_Dijkstra_path_and_dist(self, distances, previous, end):
        if self.fail_path_planning:
            raise ValueError("synthetic planner failure")
        target = tuple(end)
        path = [target]
        cursor = previous[target]
        while cursor is not None:
            path.append(cursor)
            cursor = previous[cursor]
        path.reverse()
        return path[1:], distances[target]


def make_detector(enabled=True, trigger_steps=1):
    return LocalRevisitDetector(
        enabled=enabled,
        history_length=8,
        graph_radius=2.0,
        min_count=5,
        score_threshold=0.625,
        exit_threshold=0.5,
        progress_window=8,
        coverage_threshold=0.005,
        trigger_steps=trigger_steps,
        goal_tolerance=0.0,
        max_recovery_steps=16,
        path_failure_limit=3,
    )


def make_conservative_detector(enabled=True, trigger_steps=1):
    return LocalRevisitDetector(
        enabled=enabled,
        history_length=16,
        graph_radius=2.0,
        min_count=13,
        score_threshold=13 / 16,
        exit_threshold=0.5,
        progress_window=8,
        coverage_threshold=0.005,
        trigger_steps=trigger_steps,
        goal_tolerance=0.0,
        max_recovery_steps=16,
        path_failure_limit=3,
    )


def make_frontier_detector(
    escape_min_distance=4.0,
    escape_min_loop_distance=4.0,
):
    return LocalRevisitDetector(
        enabled=True,
        history_length=8,
        graph_radius=2.0,
        min_count=5,
        score_threshold=0.625,
        exit_threshold=0.5,
        progress_window=8,
        coverage_threshold=0.005,
        trigger_steps=1,
        goal_tolerance=0.0,
        max_recovery_steps=32,
        path_failure_limit=3,
        use_frontier_escape=True,
        escape_min_distance=escape_min_distance,
        escape_min_loop_distance=escape_min_loop_distance,
        escape_distance_eps=1.0,
        frontier_cell_size=1.0,
    )


def make_v4_detector():
    return LocalRevisitDetector(
        enabled=True,
        history_length=10,
        graph_radius=2.0,
        min_count=7,
        score_threshold=0.7,
        exit_threshold=0.5,
        progress_window=8,
        coverage_threshold=0.001,
        trigger_steps=3,
        goal_tolerance=0.0,
        max_recovery_steps=16,
        path_failure_limit=3,
        point_repeat_enabled=True,
        point_repeat_max_count=3,
        point_repeat_top_k=3,
        point_repeat_top_k_count=8,
        point_repeat_trigger_steps=3,
    )


def feed(detector, graph, positions, gains):
    decisions = []
    for position, gain in zip(positions, gains):
        decisions.append(detector.begin_step((position, 0.0), graph))
        detector.record_coverage_gain(gain)
    return decisions


class LocalRevisitRecoveryV21Test(unittest.TestCase):
    def setUp(self):
        self.graph = LineGraph(16)

    def test_case_a_forward_motion_does_not_trigger(self):
        detector = make_detector()
        decisions = feed(
            detector,
            self.graph,
            positions=list(range(12)),
            gains=[0.0] * 12,
        )
        self.assertFalse(any(item.recovery_mode for item in decisions))
        self.assertLess(detector.revisit_count, detector.min_count)

    def test_conservative_runtime_config_rejects_five_of_eight_pattern(self):
        detector = make_conservative_detector()
        positions = [1, 2, 8, 9, 10, 1, 2, 3, 2]
        decisions = feed(detector, self.graph, positions, [0.0] * len(positions))
        self.assertFalse(any(item.recovery_mode for item in decisions))

    def test_history_contains_previous_eight_positions_only(self):
        detector = make_detector()
        positions = [1, 2, 3, 2, 1, 2, 3, 2]
        feed(detector, self.graph, positions, [0.0] * len(positions))
        decision = detector.begin_step((1.0, 0.0), self.graph)
        self.assertEqual(decision.revisit_count, 8)
        self.assertEqual(len(detector.position_history), 8)
        self.assertEqual(detector.position_history[-1], (1.0, 0.0))

    def test_case_b_five_of_eight_zero_coverage_triggers(self):
        detector = make_detector()
        history = [1, 2, 8, 9, 10, 1, 2, 3]
        decisions = feed(
            detector,
            self.graph,
            positions=history + [2],
            gains=[0.0] * 9,
        )
        self.assertEqual(decisions[-1].revisit_count, 5)
        self.assertEqual(decisions[-1].revisit_score, 5 / 8)
        self.assertTrue(decisions[-1].is_recovery_action)

    def test_case_c_progress_gate_prevents_trigger(self):
        detector = make_detector()
        decisions = feed(
            detector,
            self.graph,
            positions=[1, 2, 3, 2, 1, 2, 3, 2, 1],
            gains=[0.02] * 9,
        )
        self.assertGreaterEqual(decisions[-1].revisit_count, 5)
        self.assertFalse(any(item.recovery_mode for item in decisions))

    def _trigger(self, detector):
        return feed(
            detector,
            self.graph,
            positions=[1, 2, 3, 2, 1, 2, 3, 2, 1],
            gains=[0.0] * 9,
        )[-1]

    def test_case_d_low_revisit_score_does_not_end_recovery(self):
        detector = make_detector()
        first = self._trigger(detector)
        target = tuple(first.escape_target)
        detector.position_history.clear()
        detector.position_history.extend([(15.0, 0.0)] * 8)

        second = detector.begin_step(first.next_waypoint, self.graph)
        self.assertLess(second.revisit_score, detector.exit_threshold)
        self.assertTrue(second.recovery_mode)
        self.assertTrue(second.is_recovery_action)
        self.assertEqual(tuple(second.escape_target), target)

    def test_case_e_only_target_reached_is_normal_exit(self):
        detector = make_detector()
        decision = self._trigger(detector)
        target = tuple(decision.escape_target)
        while decision.is_recovery_action:
            decision = detector.begin_step(decision.next_waypoint, self.graph)
        self.assertEqual(tuple(decision.next_waypoint or ()), ())
        self.assertEqual(decision.exit_reason, "target_reached")
        self.assertTrue(decision.target_reached)
        self.assertFalse(decision.recovery_mode)
        self.assertEqual(detector.target_reached_count, 1)
        self.assertGreater(detector.recovery_steps, 1)
        self.assertIsNone(detector.escape_target)
        self.assertIsNotNone(target)

    def test_case_f_invalid_path_replans_to_same_locked_target(self):
        detector = make_detector()
        first = self._trigger(detector)
        target = tuple(first.escape_target)
        detector.escape_path = [(15.0, 0.0)]

        second = detector.begin_step(first.next_waypoint, self.graph)
        self.assertTrue(second.is_recovery_action)
        self.assertEqual(tuple(second.escape_target), target)
        self.assertNotEqual(tuple(second.next_waypoint), (15.0, 0.0))

    def test_max_steps_has_explicit_exit_reason(self):
        detector = make_detector()
        detector.max_recovery_steps = 1
        first = self._trigger(detector)
        second = detector.begin_step(first.next_waypoint, self.graph)
        self.assertEqual(second.exit_reason, "max_steps")
        self.assertFalse(second.recovery_mode)

    def test_unreachable_target_has_explicit_exit_reason(self):
        detector = make_detector()
        first = self._trigger(detector)
        self.graph.unreachable_target = tuple(first.escape_target)
        detector.escape_path = [(15.0, 0.0)]
        second = detector.begin_step(first.next_waypoint, self.graph)
        self.assertEqual(second.exit_reason, "target_unreachable")
        self.assertFalse(second.recovery_mode)

    def test_repeated_planner_failure_has_explicit_exit_reason(self):
        detector = make_detector()
        first = self._trigger(detector)
        self.graph.fail_path_planning = True
        detector.escape_path = [(15.0, 0.0)]
        second = detector.begin_step(first.next_waypoint, self.graph)
        self.assertEqual(second.exit_reason, "path_failure")
        self.assertFalse(second.recovery_mode)

    def test_episode_end_has_explicit_exit_reason(self):
        detector = make_detector()
        first = self._trigger(detector)
        reason = detector.end_episode(first.next_waypoint)
        self.assertEqual(reason, "episode_end")
        self.assertFalse(detector.recovery_mode)

    def test_disabled_is_no_op(self):
        detector = make_detector(enabled=False)
        decisions = feed(
            detector,
            self.graph,
            positions=[1, 2, 1, 2, 1, 2, 1, 2, 1],
            gains=[0.0] * 9,
        )
        self.assertFalse(any(item.recovery_mode for item in decisions))
        self.assertEqual(len(detector.position_history), 0)
        self.assertEqual(detector.recovery_trigger_count, 0)


class PointRepeatRecoveryV40Test(unittest.TestCase):
    def setUp(self):
        self.graph = LineGraph(20)
        self.distributed_loop = [1, 2, 8, 9, 1, 2, 8, 9, 1, 2]

    def _prime(self, detector, gains=None):
        gains = gains or [0.0] * len(self.distributed_loop)
        feed(detector, self.graph, self.distributed_loop, gains)

    def test_distributed_point_loop_triggers_without_regional_majority(self):
        detector = make_v4_detector()
        self._prime(detector)

        decisions = []
        for position in (9, 1, 9):
            decisions.append(
                detector.begin_step((position, 0.0), self.graph)
            )
            detector.record_coverage_gain(0.0)

        self.assertFalse(decisions[0].recovery_mode)
        self.assertFalse(decisions[1].recovery_mode)
        self.assertTrue(decisions[2].is_recovery_action)
        self.assertEqual(decisions[2].trigger_source, "point_repeat")
        self.assertLess(decisions[2].revisit_count, detector.min_count)
        self.assertEqual(decisions[2].point_repeat_max_count, 3)
        self.assertEqual(decisions[2].point_repeat_top_k_count, 8)
        self.assertEqual(decisions[2].point_repeat_trigger_counter, 3)
        self.assertTrue(decisions[2].point_repeat_detected)

    def test_point_repeat_still_requires_low_coverage_progress(self):
        detector = make_v4_detector()
        self._prime(detector, gains=[0.01] * len(self.distributed_loop))

        decisions = []
        for position in (9, 1, 9, 1):
            decisions.append(
                detector.begin_step((position, 0.0), self.graph)
            )
            detector.record_coverage_gain(0.01)

        self.assertTrue(decisions[-1].point_repeat_detected)
        self.assertFalse(decisions[-1].low_progress_detected)
        self.assertFalse(any(item.recovery_mode for item in decisions))

    def test_regional_and_point_streaks_cannot_chain(self):
        detector = make_v4_detector()

        self.assertIsNone(detector._update_trigger_counters(True, False))
        self.assertIsNone(detector._update_trigger_counters(False, True))
        self.assertIsNone(detector._update_trigger_counters(True, False))
        self.assertEqual(detector.trigger_counter, 1)
        self.assertEqual(detector.point_repeat_trigger_counter, 0)
        self.assertFalse(detector.recovery_mode)

    def test_episode_global_visit_counts_do_not_affect_point_evidence(self):
        detector = make_v4_detector()
        detector.visit_counts[(1.0, 0.0)] = 100
        feed(
            detector,
            self.graph,
            positions=list(range(10)),
            gains=[0.0] * 10,
        )

        decision = detector.begin_step((11.0, 0.0), self.graph)
        self.assertEqual(decision.point_repeat_max_count, 1)
        self.assertEqual(decision.point_repeat_top_k_count, 3)
        self.assertFalse(decision.point_repeat_detected)
        self.assertFalse(decision.recovery_mode)


class FrontierDrivenEscapeV30Test(unittest.TestCase):
    def setUp(self):
        self.graph = LineGraph(20)
        self.history = [1, 2, 3, 2, 1, 2, 3, 2]
        self.frontiers = {
            (6.0, 0.0),
            (7.0, 0.0),
            (10.0, 0.0),
            (11.0, 0.0),
            (12.0, 0.0),
            (13.0, 0.0),
            (14.0, 0.0),
        }

    def _trigger(self, detector, frontiers=None):
        feed(
            detector,
            self.graph,
            positions=self.history,
            gains=[0.0] * len(self.history),
        )
        return detector.begin_step(
            (1.0, 0.0),
            self.graph,
            frontier_points=(self.frontiers if frontiers is None else frontiers),
            exploration_complete=False,
        )

    def test_multiple_groups_cluster_utility_and_reachable_target(self):
        detector = make_frontier_detector()
        groups = detector.cluster_frontiers(
            {(0.0, 0.0), (1.0, 1.0), (4.0, 0.0)}
        )
        self.assertEqual([group.frontier_count for group in groups], [2, 1])

        decision = self._trigger(detector)
        self.assertTrue(decision.is_recovery_action)
        self.assertEqual(decision.candidate_num, 2)
        self.assertEqual(decision.selected_group_id, 1)
        self.assertEqual(decision.frontier_count, 5)
        self.assertEqual(tuple(decision.escape_target), (12.0, 0.0))
        self.assertEqual(decision.navigation_distance, 11.0)
        self.assertEqual(decision.loop_distance, 9.0)
        self.assertAlmostEqual(decision.utility, 5 / 12)
        self.assertEqual(decision.target_type, "frontier")
        self.assertIsNotNone(
            self.graph.check_node_exist_in_dict(decision.escape_target)
        )

    def test_all_candidates_too_close_uses_best_utility_fallback(self):
        detector = make_frontier_detector(
            escape_min_distance=20.0,
            escape_min_loop_distance=20.0,
        )
        decision = self._trigger(detector)
        self.assertTrue(decision.is_recovery_action)
        self.assertEqual(decision.target_type, "frontier_filter_fallback")
        self.assertEqual(decision.selected_group_id, 1)
        self.assertEqual(tuple(decision.escape_target), (12.0, 0.0))

    def test_no_frontier_uses_farthest_reachable_graph_node(self):
        detector = make_frontier_detector()
        decision = self._trigger(detector, frontiers=set())
        self.assertTrue(decision.is_recovery_action)
        self.assertEqual(decision.candidate_num, 0)
        self.assertIsNone(decision.selected_group_id)
        self.assertEqual(decision.target_type, "graph_fallback")
        self.assertEqual(tuple(decision.escape_target), (19.0, 0.0))
        self.assertEqual(decision.navigation_distance, 18.0)
        self.assertEqual(decision.loop_distance, 16.0)

    def test_no_frontier_allows_completed_exploration_to_terminate(self):
        detector = make_frontier_detector()
        feed(
            detector,
            self.graph,
            positions=self.history,
            gains=[0.0] * len(self.history),
        )
        decision = detector.begin_step(
            (1.0, 0.0),
            self.graph,
            frontier_points=set(),
            exploration_complete=True,
        )
        self.assertFalse(decision.recovery_mode)
        self.assertFalse(decision.is_recovery_action)
        self.assertEqual(detector.last_exit_reason, "exploration_complete")

    def test_frontier_target_stays_locked_until_reached(self):
        detector = make_frontier_detector()
        decision = self._trigger(detector)
        target = tuple(decision.escape_target)
        while decision.is_recovery_action:
            decision = detector.begin_step(
                decision.next_waypoint,
                self.graph,
                frontier_points={(4.0, 0.0)},
                exploration_complete=False,
            )
            if decision.recovery_mode:
                self.assertEqual(tuple(decision.escape_target), target)
        self.assertEqual(decision.exit_reason, "target_reached")
        self.assertTrue(decision.target_reached)
        self.assertFalse(decision.recovery_mode)

    def test_switch_off_restores_nearest_node_selection(self):
        detector = make_detector()
        decision = feed(
            detector,
            self.graph,
            positions=self.history + [1],
            gains=[0.0] * 9,
        )[-1]
        self.assertEqual(decision.target_type, "nearest_node")
        self.assertEqual(tuple(decision.escape_target), (4.0, 0.0))


if __name__ == "__main__":
    unittest.main()

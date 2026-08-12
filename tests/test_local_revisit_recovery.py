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
        return distances, previous

    def get_Dijkstra_path_and_dist(self, distances, previous, end):
        target = tuple(end)
        path = [target]
        cursor = previous[target]
        while cursor is not None:
            path.append(cursor)
            cursor = previous[cursor]
        path.reverse()
        return path[1:], distances[target]


def make_detector(enabled=True, trigger_steps=2):
    return LocalRevisitDetector(
        enabled=enabled,
        history_length=4,
        graph_radius=1.0,
        score_threshold=0.7,
        exit_threshold=0.4,
        progress_window=3,
        coverage_threshold=0.005,
        trigger_steps=trigger_steps,
    )


def feed(detector, graph, positions, gains):
    decisions = []
    for position, gain in zip(positions, gains):
        decisions.append(detector.begin_step((position, 0.0), graph))
        detector.record_coverage_gain(gain)
    return decisions


class LocalRevisitRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.graph = LineGraph(8)

    def test_case_a_forward_motion_does_not_trigger(self):
        detector = make_detector()
        decisions = feed(
            detector,
            self.graph,
            positions=[0, 1, 2, 3, 4, 5, 6],
            gains=[0.01] * 7,
        )
        self.assertFalse(any(item.recovery_mode for item in decisions))
        self.assertLess(detector.revisit_score, detector.score_threshold)

    def test_case_b_local_oscillation_triggers(self):
        detector = make_detector()
        decisions = feed(
            detector,
            self.graph,
            positions=[1, 2, 3, 2, 1, 2],
            gains=[0.0] * 6,
        )
        self.assertGreater(detector.revisit_score, detector.score_threshold)
        self.assertTrue(any(item.is_recovery_action for item in decisions))
        self.assertEqual(detector.recovery_trigger_count, 1)

    def test_case_c_progress_gate_prevents_early_trigger(self):
        detector = make_detector(trigger_steps=1)
        decisions = feed(
            detector,
            self.graph,
            positions=[0, 1, 2, 3, 2, 1],
            gains=[0.02] * 6,
        )
        self.assertGreater(detector.revisit_score, detector.score_threshold)
        self.assertGreater(
            detector.recent_mean_coverage_gain,
            detector.coverage_threshold,
        )
        self.assertFalse(any(item.recovery_mode for item in decisions))

    def test_case_d_fixed_escape_target_and_exit(self):
        detector = make_detector(trigger_steps=1)
        decisions = feed(
            detector,
            self.graph,
            positions=[1, 2, 1, 2],
            gains=[0.0] * 4,
        )
        first = decisions[-1]
        self.assertTrue(first.is_recovery_action)
        target = tuple(first.escape_target)
        self.assertGreater(abs(target[0] - 2.0), detector.graph_radius)
        self.assertIn(
            tuple(first.next_waypoint),
            self.graph.nodes_dict.find((2.0, 0.0)).data.neighbor_set,
        )

        second = detector.begin_step(first.next_waypoint, self.graph)
        detector.record_coverage_gain(0.0)
        self.assertTrue(second.is_recovery_action)
        self.assertEqual(tuple(second.escape_target), target)

        final = detector.begin_step(second.next_waypoint, self.graph)
        self.assertFalse(final.recovery_mode)
        self.assertIsNone(final.escape_target)

    def test_case_e_disabled_is_no_op(self):
        detector = make_detector(enabled=False, trigger_steps=1)
        decisions = feed(
            detector,
            self.graph,
            positions=[1, 2, 1, 2, 1, 2],
            gains=[0.0] * 6,
        )
        self.assertFalse(any(item.recovery_mode for item in decisions))
        self.assertEqual(len(detector.position_history), 0)
        self.assertEqual(detector.recovery_trigger_count, 0)


if __name__ == "__main__":
    unittest.main()

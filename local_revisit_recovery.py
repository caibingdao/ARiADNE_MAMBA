from collections import Counter, deque
from dataclasses import dataclass

import numpy as np


def _coord_key(coords):
    coords = np.asarray(coords, dtype=float).reshape(2)
    return float(coords[0]), float(coords[1])


@dataclass(frozen=True)
class RecoveryDecision:
    next_waypoint: object = None
    is_recovery_action: bool = False
    revisit_score: float = 0.0
    recent_mean_coverage_gain: float = 0.0
    revisit_trigger_counter: int = 0
    recovery_mode: bool = False
    escape_target: object = None
    escape_path_length: int = 0


class LocalRevisitDetector:
    """Episode-local revisit detector and fixed-target escape controller."""

    def __init__(
        self,
        enabled,
        history_length,
        graph_radius,
        score_threshold,
        exit_threshold,
        progress_window,
        coverage_threshold,
        trigger_steps,
    ):
        if history_length <= 0 or progress_window <= 0 or trigger_steps <= 0:
            raise ValueError("History, progress, and trigger windows must be positive")
        if graph_radius < 0:
            raise ValueError("graph_radius must be non-negative")
        if not 0 <= exit_threshold < score_threshold <= 1:
            raise ValueError(
                "Expected 0 <= exit_threshold < score_threshold <= 1"
            )

        self.enabled = bool(enabled)
        self.history_length = int(history_length)
        self.graph_radius = float(graph_radius)
        self.score_threshold = float(score_threshold)
        self.exit_threshold = float(exit_threshold)
        self.progress_window = int(progress_window)
        self.coverage_threshold = float(coverage_threshold)
        self.trigger_steps = int(trigger_steps)
        self.reset()

    def reset(self):
        self.position_history = deque(maxlen=self.history_length)
        self.coverage_gains = deque(maxlen=self.progress_window)
        self.visit_counts = Counter()
        self.trigger_counter = 0
        self.recovery_mode = False
        self.recovery_trigger_count = 0
        self.recovery_steps = 0
        self.escape_target = None
        self.escape_path = []
        self.revisit_score = 0.0
        self.recent_mean_coverage_gain = 0.0
        self.last_neighborhood = set()

    def record_coverage_gain(self, delta_coverage):
        if self.enabled:
            self.coverage_gains.append(float(delta_coverage))

    @staticmethod
    def _all_node_keys(node_manager):
        return [
            _coord_key(node.data.coords)
            for node in node_manager.nodes_dict.__iter__()
        ]

    def _nearest_current_node(self, coords, node_manager):
        key = _coord_key(coords)
        if node_manager.check_node_exist_in_dict(key) is not None:
            return key
        nodes = self._all_node_keys(node_manager)
        if not nodes:
            return None
        return min(nodes, key=lambda node: np.linalg.norm(np.subtract(node, key)))

    def _map_history_to_current_graph(self, node_manager):
        return [
            mapped
            for mapped in (
                self._nearest_current_node(coords, node_manager)
                for coords in self.position_history
            )
            if mapped is not None
        ]

    def _replan_to_fixed_target(self, current, node_manager):
        if self.escape_target is None:
            return False
        dist, prev = node_manager.Dijkstra(current)
        if dist.get(self.escape_target, 1e8) >= 1e8:
            self.escape_path = []
            return False
        path, _ = node_manager.get_Dijkstra_path_and_dist(
            dist,
            prev,
            self.escape_target,
        )
        self.escape_path = [_coord_key(coords) for coords in path]
        return bool(self.escape_path) or current == self.escape_target

    def _enter_recovery(self, current, dist, prev, node_manager):
        candidates = [
            node
            for node, distance in dist.items()
            if distance < 1e8 and distance > self.graph_radius
        ]
        if not candidates:
            self.trigger_counter = 0
            return False

        # Take the nearest escape node; visit count deterministically breaks ties.
        self.escape_target = min(
            candidates,
            key=lambda node: (dist[node], self.visit_counts[node], node),
        )
        path, _ = node_manager.get_Dijkstra_path_and_dist(
            dist,
            prev,
            self.escape_target,
        )
        path = [_coord_key(coords) for coords in path]
        if not path:
            self.escape_target = None
            self.trigger_counter = 0
            return False

        self.escape_path = path
        self.recovery_mode = True
        self.recovery_trigger_count += 1
        self.trigger_counter = 0
        return True

    def _leave_recovery(self):
        self.recovery_mode = False
        self.escape_target = None
        self.escape_path = []
        self.trigger_counter = 0
        # Re-arm only after collecting fresh evidence, preventing rapid toggling.
        self.position_history.clear()
        self.coverage_gains.clear()

    def _path_next_step_is_valid(self, current, node_manager):
        if not self.escape_path:
            return False
        current_node = node_manager.check_node_exist_in_dict(current)
        if current_node is None:
            return False
        return self.escape_path[0] in {
            _coord_key(coords) for coords in current_node.data.neighbor_set
        }

    def begin_step(self, current_coords, node_manager):
        if not self.enabled:
            return RecoveryDecision()

        current = self._nearest_current_node(current_coords, node_manager)
        if current is None:
            return RecoveryDecision()
        self.position_history.append(_coord_key(current_coords))
        self.visit_counts[current] += 1

        while self.escape_path and self.escape_path[0] == current:
            self.escape_path.pop(0)
        if self.recovery_mode and current == self.escape_target:
            self._leave_recovery()

        dist, prev = node_manager.Dijkstra(
            current,
            boundary=None if self.recovery_mode else self.graph_radius,
        )
        self.last_neighborhood = {
            node for node, distance in dist.items()
            if distance <= self.graph_radius
        }
        mapped_history = self._map_history_to_current_graph(node_manager)
        self.revisit_score = (
            sum(node in self.last_neighborhood for node in mapped_history)
            / len(mapped_history)
            if mapped_history else 0.0
        )
        self.recent_mean_coverage_gain = (
            float(np.mean(self.coverage_gains)) if self.coverage_gains else 0.0
        )

        if self.recovery_mode and self.revisit_score < self.exit_threshold:
            self._leave_recovery()

        evidence_ready = (
            len(self.position_history) == self.history_length
            and len(self.coverage_gains) == self.progress_window
        )
        abnormal = (
            evidence_ready
            and self.revisit_score > self.score_threshold
            and self.recent_mean_coverage_gain < self.coverage_threshold
        )
        if not self.recovery_mode:
            self.trigger_counter = self.trigger_counter + 1 if abnormal else 0
            if self.trigger_counter >= self.trigger_steps:
                # The bounded neighborhood run may not contain escape candidates.
                dist, prev = node_manager.Dijkstra(current)
                self._enter_recovery(current, dist, prev, node_manager)

        if self.recovery_mode:
            if not self._path_next_step_is_valid(current, node_manager):
                if not self._replan_to_fixed_target(current, node_manager):
                    self._leave_recovery()
            if self.recovery_mode and self.escape_path:
                self.recovery_steps += 1
                return self._decision(self.escape_path[0], True)

        return self._decision(None, False)

    def _decision(self, next_waypoint, is_recovery_action):
        target = None
        if self.escape_target is not None:
            target = np.asarray(self.escape_target, dtype=float)
        return RecoveryDecision(
            next_waypoint=(
                np.asarray(next_waypoint, dtype=float)
                if next_waypoint is not None else None
            ),
            is_recovery_action=is_recovery_action,
            revisit_score=self.revisit_score,
            recent_mean_coverage_gain=self.recent_mean_coverage_gain,
            revisit_trigger_counter=self.trigger_counter,
            recovery_mode=self.recovery_mode,
            escape_target=target,
            escape_path_length=len(self.escape_path),
        )

    def debug_state(self):
        return {
            "history": list(self.position_history),
            "neighborhood": list(self.last_neighborhood),
            "revisit_score": self.revisit_score,
            "recent_mean_coverage_gain": self.recent_mean_coverage_gain,
            "revisit_trigger_counter": self.trigger_counter,
            "recovery_mode": self.recovery_mode,
            "recovery_trigger_count": self.recovery_trigger_count,
            "recovery_steps": self.recovery_steps,
            "escape_target": self.escape_target,
            "escape_path": list(self.escape_path),
            "escape_path_length": len(self.escape_path),
        }

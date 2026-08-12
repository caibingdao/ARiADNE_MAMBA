"""Transition-aligned temporal features and local-frontier reward helpers."""

from dataclasses import dataclass
import math
from typing import Iterable, Optional, Tuple

import numpy as np


RAW_TEMPORAL_FEATURE_DIM = 9


@dataclass(frozen=True)
class TransitionFeature:
    """One completed ``s_t, a_t, s_(t+1)`` transition."""

    raw_feature: np.ndarray
    step_distance: float
    action_angle: float
    action_turn_angle: float


@dataclass(frozen=True)
class LocalCompletionReward:
    reward: float
    weight: float
    completion: float


def wrap_angle(angle: float) -> float:
    """Wrap an angle to [-pi, pi] without a discontinuous modulo branch."""
    return float(math.atan2(math.sin(angle), math.cos(angle)))


def local_frontiers(
    frontiers: Iterable[Tuple[float, float]],
    robot_position,
    radius: float,
) -> np.ndarray:
    """Return every detected frontier within ``radius`` of the pre-action pose."""
    if radius <= 0:
        raise ValueError("local frontier radius must be positive")
    points = _as_points(frontiers)
    if points.size == 0:
        return points
    center = np.asarray(robot_position, dtype=np.float64).reshape(2)
    distances = np.linalg.norm(points - center, axis=1)
    return points[distances <= radius]


def local_frontier_persistence(
    local_before,
    global_after,
    match_tolerance: float,
) -> float:
    """Match pre-action local frontiers to post-action global frontiers.

    Matching is greedy one-to-one by increasing Euclidean distance.  The small
    tolerance handles grid/downsampling jitter without letting one post-action
    point account for several pre-action frontiers.
    """
    if match_tolerance < 0:
        raise ValueError("frontier match tolerance must be non-negative")
    before = _as_points(local_before)
    after = _as_points(global_after)
    if len(before) == 0:
        return 0.0
    if len(after) == 0:
        return 0.0

    distances = np.linalg.norm(
        before[:, None, :] - after[None, :, :],
        axis=-1,
    )
    candidate_pairs = np.argwhere(distances <= match_tolerance)
    if len(candidate_pairs) == 0:
        return 0.0
    candidate_pairs = sorted(
        candidate_pairs.tolist(),
        key=lambda pair: distances[pair[0], pair[1]],
    )
    matched_before = set()
    matched_after = set()
    for before_index, after_index in candidate_pairs:
        if before_index in matched_before or after_index in matched_after:
            continue
        matched_before.add(before_index)
        matched_after.add(after_index)

    persistence = len(matched_before) / len(before)
    return float(np.clip(persistence, 0.0, 1.0))


def adaptive_local_completion_reward(
    local_frontier_count: int,
    persistence: float,
    lambda_min: float,
    lambda_max: float,
    frontier_half_saturation: float,
) -> LocalCompletionReward:
    """Compute lambda_t * (1 - P_t), explicitly gated when F_t^loc is zero."""
    if local_frontier_count < 0:
        raise ValueError("local_frontier_count must be non-negative")
    if not 0 <= persistence <= 1:
        raise ValueError("local frontier persistence must be in [0, 1]")
    if lambda_min < 0 or lambda_max < lambda_min:
        raise ValueError("reward weights must satisfy 0 <= min <= max")
    if frontier_half_saturation <= 0:
        raise ValueError("frontier_half_saturation must be positive")
    if local_frontier_count == 0:
        return LocalCompletionReward(reward=0.0, weight=lambda_min, completion=0.0)

    weight = lambda_min + (lambda_max - lambda_min) * (
        local_frontier_count
        / (local_frontier_count + frontier_half_saturation)
    )
    weight = float(np.clip(weight, lambda_min, lambda_max))
    completion = float(np.clip(1.0 - persistence, 0.0, 1.0))
    return LocalCompletionReward(
        reward=weight * completion,
        weight=weight,
        completion=completion,
    )


def build_transition_feature(
    position_before,
    position_after,
    heading_before: float,
    previous_action_angle: Optional[float],
    delta_coverage: float,
    delta_frontier: int,
    local_frontier_count: int,
    local_persistence: float,
    distance_max: float,
    delta_frontier_scale: float,
    local_frontier_max: float,
) -> TransitionFeature:
    """Build the normalized 9D token for action t and its resulting state."""
    if distance_max <= 0 or delta_frontier_scale <= 0:
        raise ValueError("temporal normalization scales must be positive")
    if local_frontier_max <= 0:
        raise ValueError("local_frontier_max must be positive")
    if local_frontier_count < 0:
        raise ValueError("local_frontier_count must be non-negative")
    if not 0 <= local_persistence <= 1:
        raise ValueError("local_persistence must be in [0, 1]")

    before = np.asarray(position_before, dtype=np.float64).reshape(2)
    after = np.asarray(position_after, dtype=np.float64).reshape(2)
    movement = after - before
    step_distance = float(np.linalg.norm(movement))
    if step_distance > np.finfo(np.float64).eps:
        action_angle = float(math.atan2(movement[1], movement[0]))
    else:
        # The action space normally excludes staying put.  This fallback keeps
        # malformed transitions finite and egocentrically neutral.
        action_angle = wrap_angle(heading_before)

    egocentric_angle = wrap_angle(action_angle - heading_before)
    if previous_action_angle is None:
        action_turn_angle = 0.0
    else:
        action_turn_angle = wrap_angle(action_angle - previous_action_angle)

    normalized_delta_frontier = (
        math.copysign(math.log1p(abs(delta_frontier)), delta_frontier)
        / math.log1p(delta_frontier_scale)
        if delta_frontier != 0
        else 0.0
    )
    raw_feature = np.asarray(
        [
            step_distance / distance_max,
            math.sin(egocentric_angle),
            math.cos(egocentric_angle),
            math.sin(action_turn_angle),
            math.cos(action_turn_angle),
            float(delta_coverage),
            normalized_delta_frontier,
            local_frontier_count / local_frontier_max,
            float(local_persistence),
        ],
        dtype=np.float32,
    )
    if raw_feature.shape != (RAW_TEMPORAL_FEATURE_DIM,):
        raise AssertionError("transition temporal feature must be 9D")
    if not np.isfinite(raw_feature).all():
        raise ValueError("transition temporal feature contains non-finite values")
    return TransitionFeature(
        raw_feature=raw_feature,
        step_distance=step_distance,
        action_angle=action_angle,
        action_turn_angle=action_turn_angle,
    )


def _as_points(points) -> np.ndarray:
    values = list(points) if isinstance(points, set) else points
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    return array.reshape(-1, 2)

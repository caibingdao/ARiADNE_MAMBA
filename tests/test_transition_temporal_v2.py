import math
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

import parameter
from models.history_encoder import HistoryStateEncoder
from models.mamba_encoder import MambaTemporalEncoder, OfficialMamba
from models.rollout_history_cache import RolloutHistoryCache
from model import PolicyNet
from replay_buffer import (
    EpisodeTrajectory,
    TrajectoryReplayBuffer,
    TrajectoryStep,
)
from temporal_features import (
    adaptive_local_completion_reward,
    build_transition_feature,
    local_frontier_persistence,
)
from worker import Worker


def make_observation(value):
    return (
        torch.full((3, 4), value),
        torch.zeros(1, 3, dtype=torch.bool),
        torch.zeros(3, 3, dtype=torch.bool),
        torch.zeros(1, 1, dtype=torch.long),
        torch.arange(3, dtype=torch.long).reshape(3, 1),
        torch.zeros(1, 3, dtype=torch.bool),
    )


def build_feature(
    before,
    after,
    heading=0.0,
    previous_angle=None,
    delta_coverage=0.0,
    delta_frontier=0,
    local_count=0,
    persistence=0.0,
):
    return build_transition_feature(
        position_before=before,
        position_after=after,
        heading_before=heading,
        previous_action_angle=previous_angle,
        delta_coverage=delta_coverage,
        delta_frontier=delta_frontier,
        local_frontier_count=local_count,
        local_persistence=persistence,
        distance_max=10.0,
        delta_frontier_scale=100.0,
        local_frontier_max=20.0,
    )


class TransitionFeatureTest(unittest.TestCase):
    def test_angle_features_cover_cardinal_and_wrap_cases(self):
        east = build_feature([0, 0], [1, 0])
        north = build_feature([0, 0], [0, 1])
        south = build_feature([0, 0], [0, -1])

        np.testing.assert_allclose(east.raw_feature[1:3], [0, 1], atol=1e-6)
        np.testing.assert_allclose(north.raw_feature[1:3], [1, 0], atol=1e-6)
        np.testing.assert_allclose(south.raw_feature[1:3], [-1, 0], atol=1e-6)

        current_angle = -math.pi + 0.01
        wrapped_turn = build_feature(
            [0, 0],
            [math.cos(current_angle), math.sin(current_angle)],
            previous_angle=math.pi - 0.01,
        )
        self.assertAlmostEqual(
            wrapped_turn.raw_feature[3],
            math.sin(0.02),
            places=6,
        )
        self.assertAlmostEqual(
            wrapped_turn.raw_feature[4],
            math.cos(0.02),
            places=6,
        )

    def test_first_transition_has_zero_turn_without_nan(self):
        first = build_feature([1, 1], [1, 2], previous_angle=None)
        np.testing.assert_allclose(first.raw_feature[3:5], [0, 1], atol=1e-6)
        self.assertTrue(np.isfinite(first.raw_feature).all())

    def test_transition_and_replay_alignment(self):
        specifications = [
            ([0, 0], [3, 4], 0.0, None, 0.10, 3),
            ([3, 4], [3, 6], math.pi / 2, math.atan2(4, 3), 0.03, -2),
            ([3, 6], [2, 6], math.pi, math.pi / 2, 0.01, 0),
        ]
        episode = EpisodeTrajectory(episode_id=7)
        expected = []
        for index, spec in enumerate(specifications):
            feature = build_feature(
                spec[0],
                spec[1],
                heading=spec[2],
                previous_angle=spec[3],
                delta_coverage=spec[4],
                delta_frontier=spec[5],
            )
            expected.append(torch.from_numpy(feature.raw_feature.copy()))
            episode.append(
                TrajectoryStep(
                    observation=make_observation(float(index)),
                    action=index,
                    reward=float(index),
                    next_observation=make_observation(float(index + 1)),
                    temporal_feature=expected[-1],
                    done=index == 2,
                    step_index=index,
                )
            )

        self.assertAlmostEqual(expected[0][0].item(), 0.5, places=6)
        self.assertAlmostEqual(expected[0][5].item(), 0.10, places=6)
        expected_delta_frontier = math.log1p(3) / math.log1p(100)
        self.assertAlmostEqual(
            expected[0][6].item(), expected_delta_frontier, places=6
        )

        batch = TrajectoryReplayBuffer._collate_aligned_transitions(
            [(episode, 1)],
            sequence_length=3,
        )
        current_valid = ~batch.current_history.padding_mask[0]
        next_valid = ~batch.next_history.padding_mask[0]
        torch.testing.assert_close(
            batch.current_history.raw_features[0, current_valid],
            torch.stack(expected[:1]),
        )
        torch.testing.assert_close(
            batch.next_history.raw_features[0, next_valid],
            torch.stack(expected[:2]),
        )
        self.assertEqual(int(batch.step_indices[0]), 1)


class FrontierPersistenceAndRewardTest(unittest.TestCase):
    def test_persistence_is_one_to_one_and_tolerant(self):
        local_before = np.asarray([[0, 0], [1, 0], [2, 0], [3, 0]])
        global_after = np.asarray([[1.02, 0], [3.02, 0], [20, 20]])
        persistence = local_frontier_persistence(
            local_before,
            global_after,
            match_tolerance=0.05,
        )
        self.assertEqual(persistence, 0.5)

        # A single post-action point cannot match two nearby old frontiers.
        self.assertEqual(
            local_frontier_persistence(
                [[0, 0], [0.02, 0]],
                [[0.01, 0]],
                match_tolerance=0.05,
            ),
            0.5,
        )

    def test_adaptive_reward_gate_completion_and_bounds(self):
        no_frontier = adaptive_local_completion_reward(0, 0.0, 0.0, 1.0, 10)
        self.assertEqual(no_frontier.reward, 0.0)
        self.assertEqual(no_frontier.completion, 0.0)

        completed = adaptive_local_completion_reward(100, 0.0, 0.0, 1.0, 10)
        persistent = adaptive_local_completion_reward(100, 0.99, 0.0, 1.0, 10)
        self.assertGreater(completed.reward, 0.9)
        self.assertLess(persistent.reward, 0.02)

        for count in (1, 10, 100, 10000):
            result = adaptive_local_completion_reward(count, 0.5, 0.1, 0.7, 10)
            self.assertGreaterEqual(result.weight, 0.1)
            self.assertLessEqual(result.weight, 0.7)


class TemporalShapeAndPaddingTest(unittest.TestCase):
    def test_raw_projection_and_mamba_shapes(self):
        raw = torch.randn(2, 4, 9)
        projection = HistoryStateEncoder(token_dim=128)
        projected = projection(raw)
        self.assertEqual(raw.shape, (2, 4, 9))
        self.assertEqual(projected.shape, (2, 4, 128))

        with mock.patch(
            "models.mamba_encoder.OfficialMamba",
            side_effect=lambda **unused: nn.Identity(),
        ):
            mamba = MambaTemporalEncoder(d_model=128)
        output = mamba(projected)
        self.assertEqual(output.shape, (2, 128))

    def test_left_padding_does_not_change_final_state(self):
        tokens = torch.randn(2, 5, 16)
        padding_mask = torch.tensor(
            [
                [True, True, False, False, False],
                [True, True, True, True, True],
            ]
        )
        with mock.patch(
            "models.mamba_encoder.OfficialMamba",
            side_effect=lambda **unused: nn.Identity(),
        ):
            mamba = MambaTemporalEncoder(d_model=16)
        padded = mamba(tokens, padding_mask=padding_mask)
        reference = mamba(tokens[0:1, -3:])
        torch.testing.assert_close(padded[0:1], reference)
        torch.testing.assert_close(padded[1], torch.zeros_like(padded[1]))


@unittest.skipUnless(
    OfficialMamba is not None and torch.cuda.is_available(),
    "cached rollout smoke test requires official Mamba and CUDA",
)
class WorkerTemporalIntegrationTest(unittest.TestCase):
    def test_cached_worker_records_raw_transition_features(self):
        torch.manual_seed(17)
        device = torch.device("cuda")
        policy = PolicyNet(
            parameter.NODE_INPUT_DIM,
            parameter.EMBEDDING_DIM,
            use_mamba=True,
            mamba_seq_len=parameter.MAMBA_SEQ_LEN,
            mamba_d_model=parameter.MAMBA_D_MODEL,
            mamba_d_state=parameter.MAMBA_D_STATE,
            mamba_d_conv=parameter.MAMBA_D_CONV,
            mamba_expand=parameter.MAMBA_EXPAND,
            fusion_hidden_dim=parameter.FUSION_HIDDEN_DIM,
        ).to(device)
        cache = RolloutHistoryCache(
            sequence_length=parameter.MAMBA_SEQ_LEN,
            raw_feature_dim=parameter.TEMPORAL_RAW_FEATURE_DIM,
            token_dim=parameter.MAMBA_D_MODEL,
        )
        rollout_worker = Worker(
            meta_agent_id=0,
            policy_net=policy,
            global_step=88,
            device=device,
            rollout_history_cache=cache,
            policy_version=3,
        )
        with mock.patch("worker.MAX_EPISODE_STEP", 3):
            rollout_worker.run_episode()

        self.assertGreater(len(rollout_worker.trajectory), 0)
        self.assertLessEqual(len(rollout_worker.trajectory), 3)
        for step in rollout_worker.trajectory.steps:
            self.assertEqual(step.temporal_feature.shape, (9,))
            self.assertTrue(torch.isfinite(step.temporal_feature).all())
        self.assertFalse(cache.active)
        for metric_name in (
            "mean_local_frontier_count",
            "mean_local_frontier_persistence",
            "mean_local_completion_reward",
            "mean_step_distance",
            "mean_abs_action_turn_angle",
        ):
            self.assertIn(metric_name, rollout_worker.perf_metrics)


if __name__ == "__main__":
    unittest.main()

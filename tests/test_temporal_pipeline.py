import unittest

import torch

from models.history_encoder import HistoryStateEncoder
from replay_buffer import (
    EpisodeTrajectory,
    TrajectoryReplayBuffer,
    TrajectoryStep,
)


def make_observation(value: float):
    return (
        torch.full((4, 4), value, dtype=torch.float32),
        torch.zeros((1, 4), dtype=torch.bool),
        torch.zeros((4, 4), dtype=torch.bool),
        torch.zeros((1, 1), dtype=torch.long),
        torch.arange(3, dtype=torch.long).reshape(3, 1),
        torch.zeros((1, 3), dtype=torch.bool),
    )


def make_episode(episode_id: int, offset: int):
    episode = EpisodeTrajectory(episode_id=episode_id)
    for step_index in range(5):
        value = float(offset + step_index)
        raw_feature = torch.zeros(9, dtype=torch.float32)
        raw_feature[0] = value
        raw_feature[5] = step_index / 100
        raw_feature[6] = step_index - 2
        episode.append(
            TrajectoryStep(
                observation=make_observation(value),
                action=step_index % 3,
                reward=value / 10,
                next_observation=make_observation(value + 1),
                temporal_feature=raw_feature,
                done=step_index == 4,
                step_index=step_index,
            )
        )
    return episode


class TemporalReplayBufferTest(unittest.TestCase):
    def setUp(self):
        self.replay = TrajectoryReplayBuffer(capacity_steps=20)
        self.replay.add_episode(make_episode(episode_id=10, offset=100))
        self.replay.add_episode(make_episode(episode_id=20, offset=200))

    def test_sequence_sampler_preserves_episode_boundaries(self):
        self.assertEqual(self.replay.available_windows(sequence_length=3), 6)
        batch = self.replay.sample_sequences(6, 3, seed=7)
        self.assertEqual(batch.observations[0].shape, (6, 3, 4, 4))
        self.assertEqual(batch.temporal_features.shape, (6, 3, 9))

        sampled_windows = set()
        for row in range(batch.batch_size):
            episode_id = int(batch.episode_ids[row])
            start_step = int(batch.start_steps[row])
            sampled_windows.add((episode_id, start_step))
            offset = 100 if episode_id == 10 else 200
            expected = torch.arange(
                offset + start_step,
                offset + start_step + 3,
                dtype=torch.float32,
            )
            torch.testing.assert_close(
                batch.temporal_features[row, :, 0], expected
            )
        self.assertEqual(len(sampled_windows), 6)

    def test_history_encoder_builds_fixed_width_tokens(self):
        batch = self.replay.sample_sequences(2, 3, seed=3)
        encoder = HistoryStateEncoder(token_dim=8)
        tokens = encoder(batch.temporal_features)
        self.assertEqual(tokens.shape, (2, 3, 8))
        self.assertTrue(torch.isfinite(tokens).all())

    def test_current_and_next_histories_are_shifted_one_step(self):
        batch = self.replay.sample_aligned_transitions(10, 3, seed=9)
        torch.testing.assert_close(
            batch.current_history.decision_steps,
            batch.step_indices,
        )
        torch.testing.assert_close(
            batch.next_history.decision_steps,
            batch.step_indices + 1,
        )

        for row in range(batch.batch_size):
            episode_id = int(batch.episode_ids[row])
            step_index = int(batch.step_indices[row])
            offset = 100 if episode_id == 10 else 200
            current_valid = ~batch.current_history.padding_mask[row]
            next_valid = ~batch.next_history.padding_mask[row]
            expected_current_start = max(0, step_index - 3)
            expected_next_start = max(0, step_index + 1 - 3)
            torch.testing.assert_close(
                batch.current_history.raw_features[
                    row, current_valid, 0
                ],
                torch.arange(
                    offset + expected_current_start,
                    offset + step_index,
                    dtype=torch.float32,
                ),
            )
            torch.testing.assert_close(
                batch.next_history.raw_features[row, next_valid, 0],
                torch.arange(
                    offset + expected_next_start,
                    offset + step_index + 1,
                    dtype=torch.float32,
                ),
            )

    def test_history_batch_contains_no_graph_observations(self):
        batch = self.replay.sample_aligned_transitions(2, 3, seed=4)
        self.assertEqual(
            batch.current_history._fields,
            ('raw_features', 'padding_mask', 'episode_ids', 'decision_steps'),
        )


if __name__ == "__main__":
    unittest.main()

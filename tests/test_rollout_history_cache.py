import unittest

import torch

from models.history_encoder import HistoryStateEncoder
from models.rollout_history_cache import RolloutHistoryCache
from replay_buffer import HistorySequenceBatch


SEQUENCE_LENGTH = 4
RAW_FEATURE_DIM = 9
TOKEN_DIM = 32


def build_cache():
    return RolloutHistoryCache(
        sequence_length=SEQUENCE_LENGTH,
        raw_feature_dim=RAW_FEATURE_DIM,
        token_dim=TOKEN_DIM,
    )


class RolloutHistoryCacheTest(unittest.TestCase):
    def start(self, cache, episode_id=11, policy_version=2):
        cache.start_episode(
            episode_id=episode_id,
            policy_version=policy_version,
            device="cpu",
            dtype=torch.float32,
            use_mamba=True,
        )

    def append(self, cache, transition_id, encoder, episode_id=11, policy_version=2):
        raw = torch.arange(RAW_FEATURE_DIM, dtype=torch.float32) + transition_id
        token = encoder(raw.unsqueeze(0)).squeeze(0)
        cache.append(
            episode_id=episode_id,
            policy_version=policy_version,
            transition_id=transition_id,
            raw_feature=raw,
            token=token,
        )
        return raw, token

    def test_left_padded_window_is_bounded_and_detached(self):
        encoder = HistoryStateEncoder(token_dim=TOKEN_DIM)
        cache = build_cache()
        self.start(cache)
        for transition_id in range(7):
            sequence = cache.get_sequence(
                episode_id=11,
                policy_version=2,
                decision_step=transition_id,
                device="cpu",
                dtype=torch.float32,
                use_mamba=True,
            )
            self.assertEqual(
                int((~sequence.padding_mask).sum()),
                min(transition_id, SEQUENCE_LENGTH),
            )
            raw, token = self.append(cache, transition_id, encoder)
            raw.add_(1000)
            token.add_(1000)
            self.assertLessEqual(len(cache), SEQUENCE_LENGTH)
            self.assertFalse(cache.entries[-1].raw_feature.requires_grad)
            self.assertFalse(cache.entries[-1].token.requires_grad)

        self.assertEqual(
            tuple(entry.transition_id for entry in cache.entries),
            (3, 4, 5, 6),
        )
        self.assertFalse(hasattr(cache.entries[-1], "graph_embedding"))
        self.assertFalse(hasattr(cache.entries[-1], "action_feature"))

    def test_cached_projection_matches_direct_raw_history_projection(self):
        torch.manual_seed(9)
        encoder = HistoryStateEncoder(token_dim=TOKEN_DIM).eval()
        cache = build_cache()
        self.start(cache)
        raw_rows = []
        for transition_id in range(3):
            raw, _ = self.append(cache, transition_id, encoder)
            raw_rows.append(raw)

        cached = cache.get_sequence(
            episode_id=11,
            policy_version=2,
            decision_step=3,
            device="cpu",
            dtype=torch.float32,
            use_mamba=True,
        )
        raw_history = torch.stack(
            [torch.zeros(RAW_FEATURE_DIM)] + raw_rows,
            dim=0,
        ).unsqueeze(0)
        history = HistorySequenceBatch(
            raw_features=raw_history,
            padding_mask=torch.tensor([[True, False, False, False]]),
            episode_ids=torch.tensor([11]),
            decision_steps=torch.tensor([3]),
        )
        direct = encoder.encode_sequence(history)
        torch.testing.assert_close(cached.tokens, direct)
        torch.testing.assert_close(cached.padding_mask, history.padding_mask)

    def test_episode_policy_and_order_mismatch_invalidate(self):
        encoder = HistoryStateEncoder(token_dim=TOKEN_DIM)
        cache = build_cache()
        self.start(cache)
        self.append(cache, 0, encoder)
        with self.assertRaisesRegex(RuntimeError, "continuous"):
            self.append(cache, 2, encoder)
        self.assertFalse(cache.active)

        self.start(cache, episode_id=12, policy_version=3)
        cache.on_policy_update(4)
        self.assertFalse(cache.active)
        self.assertEqual(cache.policy_version, 4)

    def test_configuration_change_is_rejected(self):
        cache = build_cache()
        with self.assertRaisesRegex(RuntimeError, "dimensions changed"):
            cache.start_episode(
                episode_id=1,
                policy_version=0,
                device="cpu",
                dtype=torch.float32,
                use_mamba=True,
                raw_feature_dim=10,
            )


if __name__ == "__main__":
    unittest.main()

import torch
import torch.nn as nn

from temporal_features import RAW_TEMPORAL_FEATURE_DIM
from training_profiler import profile_section


class HistoryStateEncoder(nn.Module):
    """Project completed 9D exploration transitions into Mamba tokens."""

    def __init__(
        self,
        token_dim: int = 128,
        raw_feature_dim: int = RAW_TEMPORAL_FEATURE_DIM,
    ):
        super().__init__()
        if raw_feature_dim != RAW_TEMPORAL_FEATURE_DIM:
            raise ValueError(
                f"transition-v2 raw feature dimension must be "
                f"{RAW_TEMPORAL_FEATURE_DIM}"
            )
        if token_dim <= 0:
            raise ValueError("token_dim must be positive")

        self.raw_feature_dim = raw_feature_dim
        self.token_dim = token_dim
        self.input_norm = nn.LayerNorm(raw_feature_dim)
        self.token_projection = nn.Sequential(
            nn.Linear(raw_feature_dim, token_dim),
            nn.SiLU(),
            nn.Linear(token_dim, token_dim),
        )
        self.output_norm = nn.LayerNorm(token_dim)

    def forward(self, raw_features: torch.Tensor) -> torch.Tensor:
        if raw_features.dim() not in (2, 3):
            raise ValueError(
                "raw temporal features must have shape [batch, 9] or "
                "[batch, sequence, 9]"
            )
        if raw_features.size(-1) != self.raw_feature_dim:
            raise ValueError(
                f"Expected raw feature dimension {self.raw_feature_dim}, "
                f"got {raw_features.size(-1)}"
            )
        if not torch.isfinite(raw_features).all():
            raise ValueError("raw temporal features contain non-finite values")
        token = self.token_projection(self.input_norm(raw_features.float()))
        return self.output_norm(token)

    def encode_sequence(self, sequence_batch) -> torch.Tensor:
        """Project a left-padded [B, L, 9] replay history."""
        with profile_section("history_token_projection_ms"):
            temporal_tokens = self(sequence_batch.raw_features)
        padding_mask = sequence_batch.padding_mask
        if padding_mask.shape != temporal_tokens.shape[:2]:
            raise ValueError(
                "Temporal padding mask must have shape [batch, sequence]"
            )
        return temporal_tokens.masked_fill(
            padding_mask.bool().unsqueeze(-1),
            0,
        )

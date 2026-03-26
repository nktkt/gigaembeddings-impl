"""Tests for latent attention pooling."""

import pytest
import torch

from gigaembeddings.pooling import LatentAttentionPooling


@pytest.fixture
def device():
    return torch.device("cpu")


class TestLatentAttentionPooling:
    def test_output_shape(self, device):
        pool = LatentAttentionPooling(hidden_dim=64, num_latents=8, num_heads=4).to(device)
        x = torch.randn(2, 10, 64, device=device)
        out = pool(x)
        assert out.shape == (2, 64)

    def test_with_mask(self, device):
        pool = LatentAttentionPooling(hidden_dim=64, num_latents=8, num_heads=4).to(device)
        x = torch.randn(2, 10, 64, device=device)
        mask = torch.ones(2, 10, device=device)
        mask[0, 5:] = 0  # First sample has 5 valid tokens
        out = pool(x, mask)
        assert out.shape == (2, 64)

    def test_different_lengths(self, device):
        pool = LatentAttentionPooling(hidden_dim=32, num_latents=4, num_heads=4).to(device)
        for seq_len in [5, 50, 200]:
            x = torch.randn(1, seq_len, 32, device=device)
            out = pool(x)
            assert out.shape == (1, 32)

    def test_deterministic(self, device):
        pool = LatentAttentionPooling(hidden_dim=32, num_latents=4, num_heads=4).to(device)
        pool.eval()
        x = torch.randn(1, 10, 32, device=device)
        out1 = pool(x)
        out2 = pool(x)
        assert torch.allclose(out1, out2)

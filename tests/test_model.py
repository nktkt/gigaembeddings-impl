"""Tests for the GigaEmbeddings model."""

import torch

from gigaembeddings.model import GigaEmbeddingsConfig, GigaEmbeddingsModel


class TestGigaEmbeddingsModel:
    def test_output_shape(self):
        config = GigaEmbeddingsConfig(
            hidden_dim=64, num_layers=8, num_heads=4, num_latents=4, prune_fraction=0.25,
        )
        model = GigaEmbeddingsModel(config)
        ids = torch.randint(0, 1000, (2, 20))
        mask = torch.ones(2, 20)
        out = model(ids, mask)
        assert out.shape == (2, 64)

    def test_normalized(self):
        config = GigaEmbeddingsConfig(
            hidden_dim=64, num_layers=4, num_heads=4, num_latents=4,
            normalize_embeddings=True,
        )
        model = GigaEmbeddingsModel(config)
        ids = torch.randint(0, 1000, (3, 10))
        out = model(ids)
        norms = out.norm(dim=-1)
        assert torch.allclose(norms, torch.ones(3), atol=1e-5)

    def test_pruned_layers(self):
        config = GigaEmbeddingsConfig(num_layers=36, prune_fraction=0.25)
        model = GigaEmbeddingsModel(config)
        assert model.num_layers == 27

    def test_encode_alias(self):
        config = GigaEmbeddingsConfig(hidden_dim=32, num_layers=2, num_heads=4, num_latents=2)
        model = GigaEmbeddingsModel(config)
        ids = torch.randint(0, 1000, (1, 5))
        out1 = model.forward(ids)
        out2 = model.encode(ids)
        assert torch.allclose(out1, out2)

    def test_gradient_flow(self):
        config = GigaEmbeddingsConfig(hidden_dim=32, num_layers=2, num_heads=4, num_latents=2)
        model = GigaEmbeddingsModel(config)
        model.train()
        ids = torch.randint(0, 1000, (2, 10))
        out = model(ids)
        loss = out.sum()
        loss.backward()

        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        assert has_grad

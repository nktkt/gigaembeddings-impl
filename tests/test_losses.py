"""Tests for InfoNCE loss."""

import torch

from gigaembeddings.losses import CrossBatchNegativeCache, cosine_similarity_matrix, info_nce_loss


class TestCosineSimilarity:
    def test_identity(self):
        x = torch.randn(5, 32)
        sim = cosine_similarity_matrix(x, x)
        # Diagonal should be ~1
        assert torch.allclose(sim.diag(), torch.ones(5), atol=1e-5)

    def test_shape(self):
        a = torch.randn(3, 64)
        b = torch.randn(7, 64)
        sim = cosine_similarity_matrix(a, b)
        assert sim.shape == (3, 7)


class TestInfoNCELoss:
    def test_positive_loss(self):
        q = torch.randn(4, 32)
        p = torch.randn(4, 32)
        loss = info_nce_loss(q, p, temperature=0.02)
        assert loss.item() > 0

    def test_perfect_match_low_loss(self):
        q = torch.randn(4, 32)
        loss_same = info_nce_loss(q, q.clone(), temperature=0.02)
        loss_diff = info_nce_loss(q, torch.randn(4, 32), temperature=0.02)
        assert loss_same.item() < loss_diff.item()

    def test_with_hard_negatives(self):
        q = torch.randn(4, 32)
        p = torch.randn(4, 32)
        neg = torch.randn(4, 7, 32)  # 7 hard negatives per query
        loss = info_nce_loss(q, p, negative_embeds=neg, temperature=0.02)
        assert loss.item() > 0

    def test_with_cross_batch(self):
        q = torch.randn(4, 32)
        p = torch.randn(4, 32)
        cb = torch.randn(20, 32)
        loss = info_nce_loss(q, p, cross_batch_embeds=cb, temperature=0.02)
        assert loss.item() > 0

    def test_gradient_flows(self):
        q = torch.randn(4, 32, requires_grad=True)
        p = torch.randn(4, 32, requires_grad=True)
        loss = info_nce_loss(q, p)
        loss.backward()
        assert q.grad is not None
        assert q.grad.abs().sum() > 0


class TestCrossBatchCache:
    def test_update_and_get(self):
        cache = CrossBatchNegativeCache(max_size=100, embed_dim=32)
        cache.update(torch.randn(10, 32))
        cache.update(torch.randn(15, 32))
        cached = cache.get()
        assert cached is not None
        assert cached.shape == (25, 32)

    def test_max_size(self):
        cache = CrossBatchNegativeCache(max_size=20, embed_dim=32)
        for _ in range(5):
            cache.update(torch.randn(10, 32))
        assert cache.size <= 20

    def test_empty(self):
        cache = CrossBatchNegativeCache()
        assert cache.get() is None

    def test_clear(self):
        cache = CrossBatchNegativeCache()
        cache.update(torch.randn(5, 32))
        cache.clear()
        assert cache.size == 0

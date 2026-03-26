"""Tests for layer pruning."""

import torch.nn as nn

from gigaembeddings.pruning import compute_pruning_stats, prune_transformer_layers


class TestPruning:
    def test_prune_25_percent(self):
        layers = nn.ModuleList([nn.Linear(10, 10) for _ in range(36)])
        pruned = prune_transformer_layers(layers, prune_fraction=0.25)
        assert len(pruned) == 27  # 36 - 9

    def test_prune_from_end(self):
        layers = nn.ModuleList([nn.Linear(10, 10) for _ in range(12)])
        pruned = prune_transformer_layers(layers, prune_fraction=0.25, prune_from="end")
        assert len(pruned) == 9

    def test_prune_from_start(self):
        layers = nn.ModuleList([nn.Linear(10, 10) for _ in range(12)])
        pruned = prune_transformer_layers(layers, prune_fraction=0.25, prune_from="start")
        assert len(pruned) == 9

    def test_zero_pruning(self):
        layers = nn.ModuleList([nn.Linear(10, 10) for _ in range(10)])
        pruned = prune_transformer_layers(layers, prune_fraction=0.0)
        assert len(pruned) == 10


class TestPruningStats:
    def test_36_layers(self):
        stats = compute_pruning_stats(36, 0.25)
        assert stats["original_layers"] == 36
        assert stats["pruned_layers"] == 27
        assert stats["removed_layers"] == 9
        assert abs(stats["actual_fraction"] - 0.25) < 0.01

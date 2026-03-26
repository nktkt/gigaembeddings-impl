"""Strategic Layer Pruning (Section 3.3, Section 4.3).

Following Gromov et al. (2025), prune 25% of the deepest transformer layers.
The paper removes 9 out of 36 layers from GigaChat-3B, reducing to 2.5B params
with negligible quality loss (69.3 -> 69.1 on ruMTEB).
"""

from __future__ import annotations

import torch.nn as nn


def prune_transformer_layers(
    layers: nn.ModuleList,
    prune_fraction: float = 0.25,
    prune_from: str = "end",
) -> nn.ModuleList:
    """Prune a fraction of transformer layers.

    Args:
        layers: ModuleList of transformer blocks
        prune_fraction: Fraction to remove (default 0.25 = 25%)
        prune_from: "end" to remove deepest layers (paper's approach),
                    "start" to remove shallowest, "interleave" for every Nth

    Returns:
        New ModuleList with pruned layers
    """
    total = len(layers)
    num_remove = int(total * prune_fraction)

    if num_remove == 0 or num_remove >= total:
        return layers

    if prune_from == "end":
        # Remove the last N layers (paper's approach)
        keep_indices = list(range(total - num_remove))
    elif prune_from == "start":
        keep_indices = list(range(num_remove, total))
    elif prune_from == "interleave":
        step = total // num_remove
        remove_set = set(range(step - 1, total, step))
        keep_indices = [i for i in range(total) if i not in remove_set]
    else:
        raise ValueError(f"Unknown prune_from strategy: {prune_from}")

    pruned = nn.ModuleList([layers[i] for i in keep_indices])
    return pruned


def compute_pruning_stats(
    original_layers: int,
    prune_fraction: float = 0.25,
) -> dict[str, int | float]:
    """Compute statistics for layer pruning.

    Args:
        original_layers: Number of layers before pruning
        prune_fraction: Fraction to remove

    Returns:
        Dict with original, pruned, removed counts and fraction
    """
    num_remove = int(original_layers * prune_fraction)
    num_keep = original_layers - num_remove

    return {
        "original_layers": original_layers,
        "pruned_layers": num_keep,
        "removed_layers": num_remove,
        "actual_fraction": num_remove / original_layers if original_layers > 0 else 0.0,
    }

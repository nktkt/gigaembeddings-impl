"""InfoNCE Loss with hard negatives and cross-batch negatives (Section 3.1).

L = -log( phi(q, d+) / (phi(q, d+) + sum_N phi(q, n_i)) )

where phi(q, d) = exp(cos(h_q, h_d) / tau), tau = 0.02

N includes: in-batch negatives, cross-batch negatives, and hard negatives.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def cosine_similarity_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute pairwise cosine similarity.

    Args:
        a: (N, D) normalized embeddings
        b: (M, D) normalized embeddings

    Returns:
        (N, M) cosine similarity matrix
    """
    a_norm = F.normalize(a, dim=-1)
    b_norm = F.normalize(b, dim=-1)
    return a_norm @ b_norm.T


def info_nce_loss(
    query_embeds: torch.Tensor,
    positive_embeds: torch.Tensor,
    negative_embeds: torch.Tensor | None = None,
    temperature: float = 0.02,
    cross_batch_embeds: torch.Tensor | None = None,
) -> torch.Tensor:
    """InfoNCE contrastive loss.

    Args:
        query_embeds: (B, D) query embeddings
        positive_embeds: (B, D) positive document embeddings
        negative_embeds: (B, K, D) hard negatives per query, or None
        temperature: Temperature scaling (tau=0.02 in paper)
        cross_batch_embeds: (M, D) cached negatives from other batches

    Returns:
        Scalar loss
    """
    B, D = query_embeds.shape
    query_norm = F.normalize(query_embeds, dim=-1)
    pos_norm = F.normalize(positive_embeds, dim=-1)

    # In-batch negatives: (B, B)
    in_batch_sim = cosine_similarity_matrix(query_norm, pos_norm) / temperature

    # Combine all negative scores
    # Start with in-batch (excluding diagonal = positive)
    all_scores = [in_batch_sim]

    # Hard negatives
    if negative_embeds is not None:
        neg_norm = F.normalize(negative_embeds, dim=-1)  # (B, K, D)
        # (B, K) = query @ neg^T per sample
        hard_neg_scores = torch.bmm(
            query_norm.unsqueeze(1), neg_norm.transpose(1, 2)
        ).squeeze(1) / temperature
        all_scores.append(hard_neg_scores)

    # Cross-batch negatives
    if cross_batch_embeds is not None:
        cb_norm = F.normalize(cross_batch_embeds, dim=-1)  # (M, D)
        cb_scores = query_norm @ cb_norm.T / temperature  # (B, M)
        all_scores.append(cb_scores)

    # Concatenate all scores: (B, B + K + M)
    logits = torch.cat(all_scores, dim=-1)

    # Labels: positive is at index corresponding to diagonal of in-batch
    labels = torch.arange(B, device=query_embeds.device)

    return F.cross_entropy(logits, labels)


class CrossBatchNegativeCache:
    """Cache for cross-batch negatives (Section 3.2.1).

    Maintains a FIFO queue of embeddings from recent batches to expand
    the effective negative pool during contrastive pre-training.
    """

    def __init__(self, max_size: int = 65536, embed_dim: int = 2048) -> None:
        self.max_size = max_size
        self.embed_dim = embed_dim
        self._buffer: list[torch.Tensor] = []
        self._current_size = 0

    def update(self, embeddings: torch.Tensor) -> None:
        """Add embeddings from current batch to cache.

        Args:
            embeddings: (B, D) embeddings to cache (detached)
        """
        self._buffer.append(embeddings.detach().clone())
        self._current_size += embeddings.shape[0]

        # Trim if over capacity
        while self._current_size > self.max_size and len(self._buffer) > 1:
            removed = self._buffer.pop(0)
            self._current_size -= removed.shape[0]

    def get(self) -> torch.Tensor | None:
        """Get all cached embeddings.

        Returns:
            (M, D) cached embeddings or None if empty
        """
        if not self._buffer:
            return None
        return torch.cat(self._buffer, dim=0)

    @property
    def size(self) -> int:
        return self._current_size

    def clear(self) -> None:
        self._buffer.clear()
        self._current_size = 0

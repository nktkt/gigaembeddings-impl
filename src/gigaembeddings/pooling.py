"""Latent Attention Pooling (Section 3.3, Figure 1).

Cross-attention mechanism where:
- Q: LLM hidden states (B, T, D)
- K, V: Trainable latent array (num_latents, D)
- Output: Attention result -> MLP -> Mean pool -> (B, D)

Inspired by Lee et al. (2025), NV-Embed.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentAttentionPooling(nn.Module):
    """Latent attention pooling for sequence-to-vector compression.

    The trainable latent array provides a fixed set of "summary slots"
    that attend to the variable-length LLM output, producing a fixed-size
    representation regardless of input length.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_latents: int = 32,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_latents = num_latents
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        # Trainable latent array (provides K and V)
        self.latent_array = nn.Parameter(torch.randn(num_latents, hidden_dim) * 0.02)

        # Projections for cross-attention
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)  # Q from LLM output
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)  # K from latent array
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)  # V from latent array
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        # Layer norm
        self.norm_q = nn.LayerNorm(hidden_dim)
        self.norm_kv = nn.LayerNorm(hidden_dim)

        # MLP after attention
        mlp_dim = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, hidden_dim),
        )

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: (B, T, D) LLM output hidden states
            attention_mask: (B, T) binary mask (1 = valid token)

        Returns:
            (B, D) pooled embedding vector
        """
        B, T, D = hidden_states.shape

        # Q from LLM output
        q = self.q_proj(self.norm_q(hidden_states))  # (B, T, D)

        # K, V from trainable latent array
        latents = self.latent_array.unsqueeze(0).expand(B, -1, -1)  # (B, L, D)
        latents_normed = self.norm_kv(latents)
        k = self.k_proj(latents_normed)  # (B, L, D)
        v = self.v_proj(latents_normed)  # (B, L, D)

        # Reshape for multi-head attention
        q = q.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, self.num_latents, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, self.num_latents, self.num_heads, self.head_dim).transpose(1, 2)

        # Cross-attention: Q (from LLM) attends to K,V (from latent array)
        attn_out = F.scaled_dot_product_attention(q, k, v)  # (B, H, T, head_dim)
        attn_out = attn_out.transpose(1, 2).reshape(B, T, D)
        attn_out = self.out_proj(attn_out)

        # Residual + MLP
        attn_out = hidden_states + attn_out
        attn_out = attn_out + self.mlp(attn_out)

        # Mean pooling (with attention mask)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).float()  # (B, T, 1)
            pooled = (attn_out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            pooled = attn_out.mean(dim=1)

        return pooled

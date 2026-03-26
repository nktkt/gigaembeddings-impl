"""GigaEmbeddings model: decoder-only LLM adapted for text embeddings.

Architecture (Section 3.3):
1. GigaChat-3B backbone with bidirectional attention (causal mask removed)
2. 25% layer pruning (9 of 36 layers removed from the end)
3. Latent attention pooling -> L2 normalized embedding

Can use any HuggingFace causal LM as the backbone.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from gigaembeddings.pooling import LatentAttentionPooling
from gigaembeddings.prompts import format_instruction_prompt


@dataclass
class GigaEmbeddingsConfig:
    """Model configuration."""

    hidden_dim: int = 2048
    num_layers: int = 36
    num_heads: int = 16
    num_latents: int = 32
    prune_fraction: float = 0.25
    max_length: int = 512
    normalize_embeddings: bool = True


class SimpleTransformerLayer(nn.Module):
    """Simplified transformer layer for standalone testing."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        mlp_dim = dim * 4
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, dim)
        )

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # Bidirectional self-attention (no causal mask)
        normed = self.norm1(x)
        attn_out = self.attn(normed, normed, normed, key_padding_mask=attention_mask)[0]
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class GigaEmbeddingsModel(nn.Module):
    """GigaEmbeddings: decoder-only LLM adapted for embedding generation.

    Full pipeline:
    Input -> Tokenize -> Transformer (bidirectional, pruned) ->
    Latent Attention Pooling -> L2 Normalize -> Embedding
    """

    def __init__(self, config: GigaEmbeddingsConfig | None = None) -> None:
        super().__init__()
        if config is None:
            config = GigaEmbeddingsConfig()
        self.config = config

        # Compute pruned layer count
        num_keep = config.num_layers - int(config.num_layers * config.prune_fraction)

        # Token embedding
        self.embed = nn.Embedding(32000, config.hidden_dim)

        # Transformer layers (pruned)
        self.layers = nn.ModuleList(
            [
                SimpleTransformerLayer(config.hidden_dim, config.num_heads)
                for _ in range(num_keep)
            ]
        )

        self.final_norm = nn.LayerNorm(config.hidden_dim)

        # Latent attention pooling
        self.pooling = LatentAttentionPooling(
            hidden_dim=config.hidden_dim,
            num_latents=config.num_latents,
            num_heads=config.num_heads,
        )

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Generate embeddings from token IDs.

        Args:
            input_ids: (B, T) token IDs
            attention_mask: (B, T) binary mask (1=valid, 0=padding)

        Returns:
            (B, D) L2-normalized embedding vectors
        """
        x = self.embed(input_ids)

        # Key padding mask for attention (True = ignore)
        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = attention_mask == 0

        # Forward through transformer layers (bidirectional)
        for layer in self.layers:
            x = layer(x, key_padding_mask)

        x = self.final_norm(x)

        # Latent attention pooling
        pooled = self.pooling(x, attention_mask)

        # L2 normalize
        if self.config.normalize_embeddings:
            pooled = F.normalize(pooled, dim=-1)

        return pooled

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Alias for forward() for compatibility with embedding APIs."""
        return self.forward(input_ids, attention_mask)


class GigaEmbeddingsHF:
    """High-level wrapper using a HuggingFace model as backbone.

    Usage:
        model = GigaEmbeddingsHF("ai-sage/Giga-Embeddings-instruct")
        embeddings = model.encode(["Hello world", "Привет мир"])
    """

    def __init__(
        self,
        model_name: str = "ai-sage/Giga-Embeddings-instruct",
        device: str = "auto",
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.device = device
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        try:
            from transformers import AutoModel, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(
                self.model_name, device_map=self.device, trust_remote_code=True
            )
        except ImportError:
            raise ImportError("transformers required: pip install transformers torch")

    def encode(
        self,
        texts: list[str],
        task: str = "general",
        batch_size: int = 32,
    ) -> list[list[float]]:
        """Encode texts to embedding vectors.

        Args:
            texts: List of input texts
            task: Task type for instruction prompting
            batch_size: Encoding batch size

        Returns:
            List of embedding vectors
        """
        if self._model is None:
            self._load()

        assert self._tokenizer is not None and self._model is not None

        # Apply instruction prompting
        prompted = [format_instruction_prompt(t, task) for t in texts]

        all_embeddings: list[list[float]] = []
        for i in range(0, len(prompted), batch_size):
            batch = prompted[i : i + batch_size]
            inputs = self._tokenizer(
                batch, padding=True, truncation=True,
                max_length=self.max_length, return_tensors="pt",
            ).to(self._model.device)

            with torch.no_grad():
                outputs = self._model(**inputs)
                # Use last hidden state with mean pooling as fallback
                hidden = outputs.last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                pooled = F.normalize(pooled, dim=-1)

            all_embeddings.extend(pooled.cpu().tolist())

        return all_embeddings

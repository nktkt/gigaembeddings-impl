"""Demo: GigaEmbeddings model forward pass and similarity computation."""

import torch

from gigaembeddings.losses import cosine_similarity_matrix, info_nce_loss
from gigaembeddings.model import GigaEmbeddingsConfig, GigaEmbeddingsModel
from gigaembeddings.prompts import format_instruction_prompt
from gigaembeddings.training import STAGE_CONFIGS, TrainingStage


def main() -> None:
    print("GigaEmbeddings Demo\n")

    # Small model for demo
    config = GigaEmbeddingsConfig(
        hidden_dim=64, num_layers=8, num_heads=4, num_latents=4, prune_fraction=0.25,
    )
    model = GigaEmbeddingsModel(config)
    model.eval()

    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,} ({params / 1e6:.2f}M)")
    print(f"Layers: {config.num_layers} -> {model.num_layers} (after 25% pruning)\n")

    # Generate embeddings
    ids = torch.randint(0, 1000, (3, 30))
    with torch.no_grad():
        embeddings = model(ids)

    print(f"Input shape: {list(ids.shape)}")
    print(f"Embedding shape: {list(embeddings.shape)}")
    print(f"Embedding norms: {embeddings.norm(dim=-1).tolist()}\n")

    # Similarity matrix
    sim = cosine_similarity_matrix(embeddings, embeddings)
    print(f"Similarity matrix:\n{sim}\n")

    # InfoNCE loss demo
    q = torch.randn(4, 64)
    p = torch.randn(4, 64)
    neg = torch.randn(4, 7, 64)  # 7 hard negatives
    loss = info_nce_loss(q, p, neg, temperature=0.02)
    print(f"InfoNCE loss (with 7 hard negatives): {loss.item():.4f}\n")

    # Training configs
    for stage in TrainingStage:
        cfg = STAGE_CONFIGS[stage]
        print(f"{stage.value}: batch={cfg.batch_size}, hard_neg={cfg.hard_negatives_per_query}")

    # Instruction prompting
    print(f"\n{format_instruction_prompt('example text', 'retrieval_query')}")


if __name__ == "__main__":
    main()

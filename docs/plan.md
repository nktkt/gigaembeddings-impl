# GigaEmbeddings: Implementation Plan

## Summary

GigaEmbeddings trains a Russian-focused text embedding model by adapting the
GigaChat-3B decoder-only LLM through a 3-stage instruction-tuning pipeline:

1. **Contrastive pre-training** on web-scale data (Wikipedia, Reddit, etc.)
   with batch size 16,384, InfoNCE loss (tau=0.02), in-batch + cross-batch negatives
2. **Fine-tuning with hard negatives** on labeled retrieval data (MS-MARCO,
   NQ, SQuAD, MIRACL, etc.), 7 hard negatives per query, batch 512
3. **Multitask generalization** adding classification + clustering tasks,
   example-driven sampling, batch 512

Architectural innovations:
- Bidirectional attention (remove causal mask from decoder-only LLM)
- 25% layer pruning (9 of 36 transformer blocks removed)
- Latent attention pooling (cross-attention with trainable latent array)

Results: 69.1 average on ruMTEB (23 tasks), SOTA for Russian embeddings.

## MVP Scope

### Included
1. **Latent attention pooling** - full implementation
2. **Layer pruning** - prune 25% of deepest layers from any transformer
3. **InfoNCE loss** with temperature, in-batch + hard negatives
4. **3-stage training pipeline** - complete with all hyperparameters
5. **Bidirectional attention** - causal mask removal
6. **Instruction-based prompting** for embedding tasks
7. **Model wrapper** for HuggingFace models with all architectural changes
8. **Evaluation** on embedding benchmarks (cosine similarity, retrieval)
9. **Tests** for all components

### Intentionally Omitted
- GigaChat-3B weights (proprietary; use any HF causal LM as backbone)
- Web-scale training data collection
- Full ruMTEB benchmark evaluation
- Distributed training on 8xA100 cluster

## Architecture

```
Input text -> Tokenizer -> Token IDs
     |
[Transformer Backbone (decoder-only LLM)]
  - Bidirectional attention (causal mask removed)
  - 25% layer pruning (remove deepest 9/36 layers)
     |
Hidden states (B, T, D)
     |
[Latent Attention Pooling]
  - Trainable latent array L: (num_latents, D) -> K, V
  - LLM output -> Q
  - Cross-attention: Q attends to K,V
  - MLP
  - Mean pooling -> (B, D)
     |
[L2 Normalize]
     |
Embedding vector (B, D)
```

## File Plan

```
src/gigaembeddings/
  __init__.py
  model.py          Full GigaEmbeddings model
  pooling.py         Latent attention pooling
  pruning.py         Layer pruning utilities
  losses.py          InfoNCE with hard negatives, cross-batch
  training.py        3-stage training pipeline
  prompts.py         Task-specific instruction prompts

tests/
  test_pooling.py
  test_pruning.py
  test_losses.py
  test_model.py
  test_prompts.py

examples/demo.py
```

## Key Hyperparameters (Table 5)

| Parameter | Pre-training | Fine-tuning | Multitask |
|-----------|-------------|------------|-----------|
| lr        | 1e-5        | 1e-5       | 1e-5      |
| warmup    | 1000        | 500        | 500       |
| batch     | 16K         | 512        | 512       |
| max_steps | 6000        | n.a.       | n.a.      |
| max_len   | 512         | 512        | 512       |
| epochs    | n.a.        | 3          | 3         |
| tau       | 0.02        | 0.02       | 0.02      |
| weight_decay | 0.01     | 0.01       | 0.01      |
| hard_neg  | 0           | 7          | 7         |

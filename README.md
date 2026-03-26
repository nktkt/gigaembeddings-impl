# GigaEmbeddings: Efficient Russian Language Embedding Model

Unofficial implementation of **GigaEmbeddings** ([arXiv 2510.22369](https://arxiv.org/abs/2510.22369)), a three-stage framework for training high-performance Russian-focused text embeddings by adapting the GigaChat-3B decoder-only LLM.

> **Disclaimer**: This is an independent reimplementation. Not affiliated with the original authors or Salute Devices.

## What This Project Implements

### Architecture (Section 3.3)
- **Latent Attention Pooling** (Figure 1): Cross-attention where LLM hidden states provide queries, a trainable latent array provides keys/values, followed by MLP and mean pooling
- **25% Layer Pruning**: Strategic removal of deepest transformer layers (9/36 in paper, reducing to 2.5B params with 0.2 point loss on ruMTEB)
- **Bidirectional Attention**: Causal mask removal for full contextual modeling

### Training Pipeline (Section 3.2, Table 5)
- **Stage 1 - Contrastive Pre-training**: InfoNCE loss (tau=0.02), batch 16K, in-batch + cross-batch negatives, 6000 steps, web-scale data
- **Stage 2 - Fine-tuning**: Hard negatives (7 per query), batch 512, 3 epochs, labeled retrieval data (MS-MARCO, NQ, SQuAD, MIRACL)
- **Stage 3 - Multitask**: Classification + clustering tasks, example-driven sampling, batch 512, 3 epochs

### Loss Functions
- **InfoNCE** with temperature-scaled cosine similarity
- **Cross-batch negative cache** (FIFO queue for expanding negative pool)
- **Hard negative mining** support (7 negatives per query)

### Prompting (Section 4.4)
- **Instruction-based** prompts (superior: 69.3 vs prefix-based 68.5)
- Templates for retrieval, classification, clustering, STS, reranking
- Russian language prompt variants

## Project Structure

```
src/gigaembeddings/
  model.py        Full model with pruning + bidirectional attn + pooling
  pooling.py      Latent attention pooling (Figure 1)
  pruning.py      Strategic layer pruning
  losses.py       InfoNCE + cross-batch cache + hard negatives
  training.py     3-stage pipeline configs (Table 5)
  prompts.py      Task instruction templates (EN + RU)

tests/            31 tests
examples/demo.py  End-to-end demo
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Usage

```python
from gigaembeddings.model import GigaEmbeddingsConfig, GigaEmbeddingsModel
import torch

config = GigaEmbeddingsConfig(hidden_dim=2048, num_layers=36, prune_fraction=0.25)
model = GigaEmbeddingsModel(config)

ids = torch.randint(0, 32000, (1, 128))
embedding = model(ids)  # (1, 2048) L2-normalized
```

## Testing

```bash
pytest tests/ -v  # 31 tests
```

## Limitations

- No GigaChat-3B weights (proprietary); works with any causal LM backbone
- No web-scale training data
- Cannot reproduce ruMTEB evaluation without Russian benchmark data

## Citation

```bibtex
@article{kolodin2025gigaembeddings,
  title={GigaEmbeddings: Efficient Russian Language Embedding Model},
  author={Kolodin, Egor and Khomich, Daria and Savushkin, Nikita and Ianina, Anastasia and Minkin, Fyodor},
  journal={arXiv preprint arXiv:2510.22369},
  year={2025}
}
```

## License

MIT

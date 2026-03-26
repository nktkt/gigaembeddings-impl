# GigaEmbeddings: Assumptions and Limitations

## Assumptions

1. **Backbone**: Paper uses GigaChat-3B (36 layers). Our implementation works
   with any HuggingFace causal LM. Default mock uses configurable dimensions.
2. **Latent attention pooling**: Based on Figure 1 - LLM output as Q, trainable
   latent array as K/V, followed by MLP and mean pooling.
3. **Layer pruning**: Remove last 25% of transformer layers (9/36 in paper).
4. **Bidirectional attention**: Replace causal mask with full attention mask.
5. **Cross-batch negatives**: Cached from recent batches during pre-training.
6. **Hard negatives**: Mined via semantic similarity thresholds (7 per query).

## Limitations

1. No GigaChat-3B weights (proprietary by Salute Devices)
2. No web-scale training data
3. Cannot reproduce ruMTEB evaluation without Russian benchmark data
4. Cross-batch negative cache requires distributed training infrastructure

# Architecture

NeuralOpt-Alpha is composed of a **meta-controller**, a **target engine**, and a **state buffer**.

## Meta-controller

- Coordinate-wise LSTM (default) or Transformer.
- Produces per-parameter updates from encoded features.

## Feature pipeline

- Per-parameter features: gradient, momentum, second moment, weights.
- Encoded with sign and log-magnitude to handle scale.
- Global context features from layer-level statistics.

## State buffer

- Stores `m` and `v` (EMA moments) and the meta-network hidden state.
- Optional 8-bit quantization to reduce memory.

## Training loop

- Unrolled optimization using BPTT for the target model.
- Meta-parameters trained with AdamW.

## Inference

- `NeuralOptOptimizer` is a drop-in PyTorch optimizer.

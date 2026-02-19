# NeuralOpt-Alpha

NeuralOpt-Alpha is an open-source meta-learning framework for **learned optimizers**. Instead of hand-crafted update rules (SGD/AdamW), a neural network predicts parameter updates across diverse loss landscapes. The project focuses on research-grade infrastructure for training, evaluating, and deploying meta-optimizers.

## Why this exists

- Replace fixed optimizers with a learned update rule.
- Generalize across models and loss surfaces (from synthetic landscapes to real datasets).
- Encourage flat minima and strong generalization.

## Highlights

- Coordinate-wise LSTM or Transformer meta-controller.
- Global context features (layer norms, weight/grad norms).
- Quantized state buffer (8-bit option) for VRAM savings.
- BPTT meta-training with stability guards (update clipping).
- Drop-in PyTorch optimizer interface.

## Requirements

- Python 3.10+
- PyTorch 2.2+ (CPU or CUDA)
- `torchvision` for the MNIST example

## Quickstart

```bash
python -m venv .venv
. .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .

# Train a tiny meta-optimizer on synthetic 2D losses
python scripts/train_meta.py --task synthetic --steps 200
```

Optional W&B logging:

```bash
pip install -e .[wandb]
python scripts/train_meta.py --task synthetic --steps 200 --wandb
```

## Development

```bash
pip install -e .[dev]
pytest -q
```

## Testing

```bash
# Unit tests
pytest -q

# Example scripts
python examples/synthetic_2d.py
python examples/mnist.py

# Synthetic benchmark
python scripts/bench.py
```

## Example: use the learned optimizer

```python
import torch
from neural_opt.meta.lstm_controller import CoordinateWiseLSTM
from neural_opt.optim.learned_optimizer import NeuralOptOptimizer

model = torch.nn.Sequential(
    torch.nn.Linear(10, 64),
    torch.nn.ReLU(),
    torch.nn.Linear(64, 1),
)
meta = CoordinateWiseLSTM(input_dim=16, hidden_dim=32)
opt = NeuralOptOptimizer(model.parameters(), meta)

for _ in range(10):
    x = torch.randn(32, 10)
    y = torch.randn(32, 1)
    loss = torch.nn.functional.mse_loss(model(x), y)
    loss.backward()
    opt.step()
    opt.zero_grad()
```

## Project layout

- `neural_opt/meta/` meta-optimizer networks and feature encoders.
- `neural_opt/optim/` learned optimizer wrapper (torch.optim.Optimizer API).
- `neural_opt/kernels/` kernels for fast updates (Torch/CUDA stubs).
- `neural_opt/utils/` synthetic losses, quantization, logging.
- `scripts/` training and benchmarking entry points.
- `configs/` optimization profiles (A100/edge/default).
- `docs/` theory, architecture, roadmap.

## Docs

- `docs/architecture.md`
- `docs/theory.md`
- `docs/roadmap.md`

## Roadmap

- Phase 1: MLP/LSTM learned optimizer on 2D loss and MNIST.
- Phase 2: coordinate-wise LSTM, mixed precision, 8-bit state.
- Phase 3: Transformer controller, FlashAttention-2 integration.
- Phase 4: DeepSpeed ZeRO-Infinity for billion-scale training.

## Reproducibility

- Docker support in `docker/`.
- Config-driven experiments via YAML in `configs/`.
- Optional W&B tracking.

## License

MIT. See `LICENSE`.

## Support and Security

- Use GitHub Issues for bugs and feature requests.
- See `SECURITY.md` for reporting security issues.

## Disclaimer

This is research software. It is not optimized for production training of large models without further engineering.

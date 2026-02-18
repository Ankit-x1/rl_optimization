import argparse
import time

import torch

from neural_opt.meta.lstm_controller import CoordinateWiseLSTM
from neural_opt.optim.learned_optimizer import NeuralOptOptimizer
from neural_opt.utils.synthetic import make_synthetic_task


def run_optimizer(opt_name, params, loss_fn, steps, optimizer):
    for _ in range(steps):
        loss = loss_fn(params[0])
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return loss.item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--dim", type=int, default=10)
    args = parser.parse_args()

    task = make_synthetic_task(kind="quadratic", dim=args.dim)
    params = task["params"]
    loss_fn = task["loss_fn"]

    # AdamW baseline
    adam = torch.optim.AdamW(params, lr=0.1)
    t0 = time.time()
    loss_adam = run_optimizer("adam", params, loss_fn, args.steps, adam)
    t1 = time.time()

    # Re-init task
    task = make_synthetic_task(kind="quadratic", dim=args.dim)
    params = task["params"]
    loss_fn = task["loss_fn"]

    input_dim = 3 * 4 + 1 + 8
    meta = CoordinateWiseLSTM(input_dim=input_dim, hidden_dim=32)
    learned = NeuralOptOptimizer(params, meta, lr=0.1)
    t2 = time.time()
    loss_learned = run_optimizer("learned", params, loss_fn, args.steps, learned)
    t3 = time.time()

    print(f"AdamW loss={loss_adam:.6f} time={t1 - t0:.3f}s")
    print(f"Learned loss={loss_learned:.6f} time={t3 - t2:.3f}s")


if __name__ == "__main__":
    main()

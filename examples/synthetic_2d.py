import torch

from neural_opt.meta.lstm_controller import CoordinateWiseLSTM
from neural_opt.optim.learned_optimizer import NeuralOptOptimizer
from neural_opt.utils.synthetic import make_synthetic_task


def main():
    task = make_synthetic_task(kind="rosenbrock", dim=2)
    params = task["params"]
    loss_fn = task["loss_fn"]

    input_dim = 3 * 4 + 1 + 8
    meta = CoordinateWiseLSTM(input_dim=input_dim, hidden_dim=32)
    opt = NeuralOptOptimizer(params, meta, lr=0.05)

    for step in range(50):
        loss = loss_fn(params[0])
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 10 == 0:
            print(f"step={step:02d} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()

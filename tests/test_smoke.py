import torch

from neural_opt.meta.lstm_controller import CoordinateWiseLSTM
from neural_opt.optim.learned_optimizer import NeuralOptOptimizer


def test_smoke_step():
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2)
    input_dim = 3 * 4 + 1 + 8
    meta = CoordinateWiseLSTM(input_dim=input_dim, hidden_dim=16)
    opt = NeuralOptOptimizer(model.parameters(), meta, lr=0.01)

    x = torch.randn(8, 4)
    y = torch.randn(8, 2)
    loss = torch.nn.functional.mse_loss(model(x), y)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    assert torch.isfinite(loss).all()

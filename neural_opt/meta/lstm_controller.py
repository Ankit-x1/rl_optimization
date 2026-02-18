import torch
import torch.nn as nn


class CoordinateWiseLSTM(nn.Module):
    """Coordinate-wise LSTM meta-optimizer.

    The same LSTM is applied to every parameter element independently.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.cell = nn.LSTMCell(input_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)

    def initial_state(self, n: int, device=None, dtype=None):
        h = torch.zeros(n, self.hidden_dim, device=device, dtype=dtype)
        c = torch.zeros(n, self.hidden_dim, device=device, dtype=dtype)
        return h, c

    def forward(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor] | None):
        if state is None:
            state = self.initial_state(x.shape[0], device=x.device, dtype=x.dtype)
        h, c = self.cell(x, state)
        update = self.out(h).squeeze(-1)
        return update, (h, c)

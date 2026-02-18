import torch
import torch.nn as nn


class CoordinateWiseTransformer(nn.Module):
    """Coordinate-wise Transformer meta-optimizer for small experiments.

    This treats each parameter element as a token. Use only on small models.
    """

    def __init__(self, input_dim: int, model_dim: int = 64, num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.input_proj = nn.Linear(input_dim, model_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            batch_first=True,
            dim_feedforward=model_dim * 2,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.out = nn.Linear(model_dim, 1)

    def forward(self, x: torch.Tensor, state=None):
        # x: (N, input_dim)
        h = self.input_proj(x)
        h = self.encoder(h.unsqueeze(0)).squeeze(0)
        update = self.out(h).squeeze(-1)
        return update, state

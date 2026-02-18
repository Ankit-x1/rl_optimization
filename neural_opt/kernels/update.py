import torch


def apply_update(param: torch.Tensor, update: torch.Tensor, lr: float = 1.0, clip: float | None = None):
    if clip is not None:
        update = torch.clamp(update, -clip, clip)
    param.add_(update, alpha=-lr)

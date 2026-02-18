import torch
from dataclasses import dataclass


@dataclass
class QuantizedState:
    data: torch.Tensor
    scale: torch.Tensor


def quantize_8bit(x: torch.Tensor, eps: float = 1e-8) -> QuantizedState:
    max_abs = torch.max(x.abs())
    scale = torch.clamp(max_abs / 127.0, min=eps)
    q = torch.clamp((x / scale).round(), -127, 127).to(torch.int8)
    return QuantizedState(q, scale)


def dequantize_8bit(qs: QuantizedState) -> torch.Tensor:
    return qs.data.float() * qs.scale

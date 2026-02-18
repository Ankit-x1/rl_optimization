import torch
import torch.nn as nn


def encode_tensor(x: torch.Tensor) -> torch.Tensor:
    """Encode tensor with raw value, sign, and log1p magnitude."""
    sign = torch.sign(x)
    logabs = torch.log1p(x.abs())
    return torch.stack([x, sign, logabs], dim=-1)


def safe_rms(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.sqrt(torch.mean(x * x) + eps)


def weight_grad_ratio(w: torch.Tensor, g: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return safe_rms(w, eps) / (safe_rms(g, eps) + eps)


class GlobalContextModule(nn.Module):
    """Compute layer-level statistics and project them into a context vector."""

    def __init__(self, out_dim: int = 8):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(6, out_dim),
            nn.Tanh(),
        )

    def forward(self, w: torch.Tensor, g: torch.Tensor, m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        stats = torch.stack([
            safe_rms(w),
            safe_rms(g),
            safe_rms(m),
            safe_rms(v),
            torch.tensor(float(w.numel()), device=w.device, dtype=w.dtype),
            weight_grad_ratio(w, g),
        ])
        return self.proj(stats)


class FeatureEncoder(nn.Module):
    """Combine per-parameter features with optional global context."""

    def __init__(self, include_context: bool = True, context_dim: int = 8):
        super().__init__()
        self.include_context = include_context
        self.context_dim = context_dim

    def forward(
        self,
        grad: torch.Tensor,
        m: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        step: int,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Per-parameter features
        f_g = encode_tensor(grad)
        f_m = encode_tensor(m)
        f_v = encode_tensor(v)
        f_w = encode_tensor(w)
        step_feat = torch.full((*grad.shape, 1), float(step), device=grad.device, dtype=grad.dtype)
        feats = torch.cat([f_g, f_m, f_v, f_w, step_feat], dim=-1)

        if self.include_context and context is not None:
            ctx = context.view(*([1] * grad.ndim), -1).expand(*grad.shape, context.shape[-1])
            feats = torch.cat([feats, ctx], dim=-1)

        return feats

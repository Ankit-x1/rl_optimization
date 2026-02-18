import torch
from torch.optim import Optimizer

from neural_opt.kernels.update import apply_update
from neural_opt.meta.modules import FeatureEncoder, GlobalContextModule
from neural_opt.utils.quantization import quantize_8bit, dequantize_8bit, QuantizedState


class NeuralOptOptimizer(Optimizer):
    """PyTorch optimizer wrapper that delegates updates to a learned meta-network."""

    def __init__(
        self,
        params,
        meta_network,
        lr: float = 1.0,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        clip: float | None = 1.0,
        noise_std: float = 0.0,
        use_8bit: bool = False,
        context_dim: int = 8,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, clip=clip, noise_std=noise_std)
        super().__init__(params, defaults)
        self.meta_network = meta_network
        self.feature_encoder = FeatureEncoder(include_context=True, context_dim=context_dim)
        self.context_module = GlobalContextModule(out_dim=context_dim)
        self.use_8bit = use_8bit

    def _get_state_tensors(self, state, p):
        if "m" not in state:
            state["m"] = torch.zeros_like(p)
            state["v"] = torch.zeros_like(p)
        if self.use_8bit:
            m = dequantize_8bit(state["m"]) if isinstance(state["m"], QuantizedState) else state["m"]
            v = dequantize_8bit(state["v"]) if isinstance(state["v"], QuantizedState) else state["v"]
        else:
            m, v = state["m"], state["v"]
        return m, v

    def _set_state_tensors(self, state, m, v):
        if self.use_8bit:
            state["m"] = quantize_8bit(m)
            state["v"] = quantize_8bit(v)
        else:
            state["m"], state["v"] = m, v

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            clip = group["clip"]
            noise_std = group["noise_std"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                state["step"] = state.get("step", 0) + 1

                m, v = self._get_state_tensors(state, p)
                m = beta1 * m + (1 - beta1) * grad
                v = beta2 * v + (1 - beta2) * (grad * grad)

                context = self.context_module(p, grad, m, v)
                feats = self.feature_encoder(grad, m, v, p, state["step"], context)
                flat = feats.view(-1, feats.shape[-1])

                meta_state = state.get("meta_state")
                update, meta_state = self.meta_network(flat, meta_state)
                update = update.view_as(p)

                if noise_std > 0:
                    update = update + torch.randn_like(update) * noise_std

                # Optional normalization by RMS of v (approx second-order)
                denom = torch.sqrt(v) + eps
                update = update / denom

                apply_update(p, update, lr=lr, clip=clip)

                state["meta_state"] = meta_state
                self._set_state_tensors(state, m, v)

        return loss

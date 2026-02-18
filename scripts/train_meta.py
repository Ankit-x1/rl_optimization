import argparse
import time

import torch

from neural_opt.meta.lstm_controller import CoordinateWiseLSTM
from neural_opt.meta.modules import FeatureEncoder, GlobalContextModule
from neural_opt.utils.synthetic import make_synthetic_task


def meta_unroll(
    meta_net,
    encoder,
    context_module,
    kind: str,
    dim: int,
    unroll: int,
    lr: float,
    device: str,
    clip: float | None,
):
    task = make_synthetic_task(kind=kind, dim=dim, device=device)
    x = task["params"][0]
    loss_fn = task["loss_fn"]

    m = torch.zeros_like(x)
    v = torch.zeros_like(x)
    meta_state = None

    losses = []
    for t in range(1, unroll + 1):
        loss = loss_fn(x)
        losses.append(loss)
        grad = torch.autograd.grad(loss, x, create_graph=True)[0]

        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * (grad * grad)

        context = context_module(x, grad, m, v)
        feats = encoder(grad, m, v, x, t, context)
        update, meta_state = meta_net(feats.view(-1, feats.shape[-1]), meta_state)
        update = update.view_as(x)

        if clip is not None:
            update = torch.clamp(update, -clip, clip)

        x = x - lr * update / (torch.sqrt(v) + 1e-8)

    meta_loss = torch.stack(losses).mean()
    return meta_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="synthetic", choices=["synthetic"])
    parser.add_argument("--kind", default="quadratic", choices=["quadratic", "rosenbrock", "saddle"])
    parser.add_argument("--dim", type=int, default=2)
    parser.add_argument("--unroll", type=int, default=20)
    parser.add_argument("--meta-steps", type=int, default=200)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--meta-lr", type=float, default=1e-3)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="neuralopt-alpha")
    parser.add_argument("--wandb-run-name", default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    encoder = FeatureEncoder(include_context=True, context_dim=8)
    context_module = GlobalContextModule(out_dim=8)
    input_dim = 3 * 4 + 1 + 8  # 4 tensors * 3 features + step + context
    meta_net = CoordinateWiseLSTM(input_dim=input_dim, hidden_dim=32).to(device)
    opt = torch.optim.AdamW(meta_net.parameters(), lr=args.meta_lr)

    start = time.time()
    total_steps = args.steps if args.steps is not None else args.meta_steps

    wandb = None
    if args.wandb:
        try:
            import wandb as _wandb
        except Exception as exc:  # pragma: no cover
            raise SystemExit(f"W&B requested but not installed: {exc}") from exc
        wandb = _wandb
        wandb.init(project=args.wandb_project, name=args.wandb_run_name)

    for step in range(1, total_steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = meta_unroll(
            meta_net,
            encoder,
            context_module,
            kind=args.kind,
            dim=args.dim,
            unroll=args.unroll,
            lr=args.lr,
            device=device,
            clip=args.clip,
        )
        loss.backward()
        opt.step()

        if wandb is not None:
            wandb.log({"meta_loss": loss.item(), "step": step})

        if step % 20 == 0 or step == 1:
            elapsed = time.time() - start
            print(f"step {step:04d} loss={loss.item():.6f} time={elapsed:.1f}s")


if __name__ == "__main__":
    main()

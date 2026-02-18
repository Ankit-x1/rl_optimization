import torch


def _quadratic(dim: int, device=None):
    A = torch.randn(dim, dim, device=device)
    A = A @ A.T + torch.eye(dim, device=device) * 0.1
    b = torch.randn(dim, device=device)

    def loss(x):
        return 0.5 * x @ (A @ x) + b @ x

    return loss


def _rosenbrock(dim: int, device=None):
    if dim < 2:
        raise ValueError("Rosenbrock needs dim >= 2")

    def loss(x):
        total = 0.0
        for i in range(dim - 1):
            total = total + 100.0 * (x[i + 1] - x[i] ** 2) ** 2 + (1 - x[i]) ** 2
        return total

    return loss


def _saddle(dim: int, device=None):
    diag = torch.linspace(-1.0, 1.0, dim, device=device)

    def loss(x):
        return torch.sum(diag * x * x)

    return loss


def make_synthetic_task(kind: str = "quadratic", dim: int = 2, device=None):
    if kind == "quadratic":
        loss_fn = _quadratic(dim, device=device)
    elif kind == "rosenbrock":
        loss_fn = _rosenbrock(dim, device=device)
    elif kind == "saddle":
        loss_fn = _saddle(dim, device=device)
    else:
        raise ValueError(f"Unknown synthetic task: {kind}")

    x = torch.nn.Parameter(torch.randn(dim, device=device))
    return {"params": [x], "loss_fn": loss_fn}

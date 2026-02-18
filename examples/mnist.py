import sys

import torch

from neural_opt.meta.lstm_controller import CoordinateWiseLSTM
from neural_opt.optim.learned_optimizer import NeuralOptOptimizer


def main():
    try:
        from torchvision import datasets, transforms
    except Exception as exc:  # pragma: no cover
        print("torchvision is required for this example. Install it with: pip install torchvision")
        sys.exit(1)

    transform = transforms.Compose([transforms.ToTensor()])
    train_ds = datasets.MNIST(root=".data", train=True, download=True, transform=transform)
    loader = torch.utils.data.DataLoader(train_ds, batch_size=128, shuffle=True)

    model = torch.nn.Sequential(
        torch.nn.Flatten(),
        torch.nn.Linear(28 * 28, 256),
        torch.nn.ReLU(),
        torch.nn.Linear(256, 10),
    )

    input_dim = 3 * 4 + 1 + 8
    meta = CoordinateWiseLSTM(input_dim=input_dim, hidden_dim=32)
    opt = NeuralOptOptimizer(model.parameters(), meta, lr=0.01)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    for epoch in range(1):
        for i, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            if i % 200 == 0:
                print(f"epoch {epoch} step {i} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()

"""Train a small MNIST MLP with PyTorch as a reference for the CUDA project."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = SCRIPT_DIR.parent / "data"


class MNISTMLP(nn.Module):
    def __init__(self, hidden_features: int = 256) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.layers(images)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-features", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--train-limit", type=int, default=10000)
    parser.add_argument("--test-limit", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="auto selects CUDA when available",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.hidden_features < 1:
        parser.error("epochs, batch size, and hidden features must be positive")
    if args.train_limit < 1 or args.test_limit < 1:
        parser.error("train and test limits must be positive")
    if args.learning_rate <= 0:
        parser.error("learning rate must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda was requested, but CUDA is unavailable")
    return args


def make_subset(dataset, limit: int, seed: int):
    if limit >= len(dataset):
        return dataset
    generator = torch.Generator().manual_seed(seed)
    subset, _ = random_split(
        dataset,
        (limit, len(dataset) - limit),
        generator=generator,
    )
    return subset


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_function = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = loss_function(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_examples += batch_size

    return total_loss / total_examples, total_correct / total_examples


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    train_data = datasets.MNIST(
        root=args.data_dir,
        train=True,
        download=True,
        transform=transform,
    )
    test_data = datasets.MNIST(
        root=args.data_dir,
        train=False,
        download=True,
        transform=transform,
    )
    train_data = make_subset(train_data, args.train_limit, args.seed)
    test_data = make_subset(test_data, args.test_limit, args.seed + 1)

    use_pinned_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=use_pinned_memory,
    )
    test_loader = DataLoader(
        test_data,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=use_pinned_memory,
    )

    model = MNISTMLP(args.hidden_features).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    print(
        f"device={device}, train examples={len(train_data)}, "
        f"test examples={len(test_data)}"
    )

    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train_loss, train_accuracy = run_epoch(
            model, train_loader, device, optimizer
        )
        test_loss, test_accuracy = run_epoch(model, test_loader, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        print(
            f"epoch {epoch:02d}/{args.epochs}: "
            f"train loss={train_loss:.4f}, train accuracy={train_accuracy:.2%}, "
            f"test loss={test_loss:.4f}, test accuracy={test_accuracy:.2%}, "
            f"time={elapsed:.2f}s"
        )


if __name__ == "__main__":
    main()

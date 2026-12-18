"""Export and reload a small PyTorch model with torch.export."""

import argparse
from pathlib import Path

import torch
from torch import nn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("mlp.pt2"))
    args = parser.parse_args()

    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(4, 16),
        nn.ReLU(),
        nn.Linear(16, 2),
    ).eval()
    example_input = torch.randn(3, 4)

    exported_program = torch.export.export(model, (example_input,))
    torch.export.save(exported_program, args.output)

    loaded_program = torch.export.load(args.output)
    result = loaded_program.module()(example_input)
    torch.testing.assert_close(result, model(example_input))
    print(f"saved exported program to {args.output}")
    print(exported_program.graph)


if __name__ == "__main__":
    main()

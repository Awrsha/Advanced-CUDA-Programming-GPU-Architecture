from pathlib import Path

import numpy as np
from torchvision import datasets, transforms

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "mnist_data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Download and load the MNIST dataset
transform = transforms.Compose([transforms.ToTensor()])
mnist_train = datasets.MNIST(
    root=DATA_DIR, train=True, download=True, transform=transform
)
mnist_test = datasets.MNIST(
    root=DATA_DIR, train=False, download=True, transform=transform
)

# Convert to numpy arrays and normalize
X_train = mnist_train.data.numpy().reshape(-1, 28 * 28).astype(np.float32) / 255.0
y_train = mnist_train.targets.numpy().astype(np.int32)
X_test = mnist_test.data.numpy().reshape(-1, 28 * 28).astype(np.float32) / 255.0
y_test = mnist_test.targets.numpy().astype(np.int32)

# Save the data as raw binary files
X_train.tofile(OUTPUT_DIR / "X_train.bin")
y_train.tofile(OUTPUT_DIR / "y_train.bin")
X_test.tofile(OUTPUT_DIR / "X_test.bin")
y_test.tofile(OUTPUT_DIR / "y_test.bin")

with (OUTPUT_DIR / "metadata.txt").open("w", encoding="utf-8") as f:
    f.write(f"Training samples: {X_train.shape[0]}\n")
    f.write(f"Test samples: {X_test.shape[0]}\n")
    f.write(f"Input dimensions: {X_train.shape[1]}\n")
    f.write(f"Number of classes: {len(np.unique(y_train))}\n")

print(f"MNIST data was exported to {OUTPUT_DIR}")

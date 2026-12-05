import numpy as np
import matplotlib.pyplot as plt

import gzip
import struct
import urllib.request
from pathlib import Path


# Makes our random results reproducible
np.random.seed(42)


# MNIST Dataset Loader

DATA_FOLDER = Path(__file__).resolve().parent / "data"
DATA_FOLDER.mkdir(exist_ok=True)

MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t1-k-labels-idx1-ubyte.gz"
}

BASE_URL = "https://azureopendatastorage.blob.core.windows.net/mnist/"

def download_mnist():
    for filename in MNIST_FILES.values():
        file_path = DATA_FOLDER / filename

        if not file_path.exists():
            print(f"Downloading {filename}...")

            url = BASE_URL + filename
            urllib.request.urlretrieve(url, file_path)

        else:
            print(f"Already download: {filename}")


def load_images(filename):
    file_path = DATA_FOLDER / filename
    with gzip.open(file_path, "rb") as file:
        magic, count, rows, cols = struct.unpack(">IIII", file.read(16))

        if magic != 2051:
            raise ValueError("Invalid MNIST image file.")

        images = np.frombuffer(file.read(), dtype=np.uint8)
        images = images.reshape(count, rows, cols)

    return images

def load_labels(filename):
    file_path = DATA_FOLDER / filename
    with gzip.open(file_path, "rb") as file:
        magic, count = struct.unpack(">II", file.read(8))
        if magic != 2049:
            raise ValueError("Invalid MNIST label file.")
        labels = np.frombuffer(file.read(), dtype.uint8)
    return labels


# load dataset
download_mnist()

X_train = load_images(MNIST_FILES["train_images"])
y_train = load_labels(MNIST_FILES["train_labels"])

X_test = load_images(MNIST_FILES["test_images"])
y_test = load_labels(MNIST_FILES["test_labels"])

# Preparing the data

X_train = X_train.astype(np.float32) / 255.0
X_test = X_test.astype(np.float32) / 255.0

X_train = X_train[..., np.newaxis]
X_test = X_test[..., np.newaxis]

# using smaller dataset subsets

rng = np.random.default_rng(42)

train_indices = rng.choice(len(X_train), 2000, replace=False)
test_indices = rng.choice(len(X_test), 500, replace=False)

X_train = X_train[train_indices]
y_train = y_train[train_indices]

X_test = X_test[test_indices]
y_test = y_test[test_indices]

# Displaying dataset information

print("\nMNIST dataset loaded successfully!")

print("Training images:", X_train.shape)
print("Training labels:", y_train.shape)
print("Testing mages:", X_test.shape)
print("Testing labels:", y_test.shape)
print("Minimum pixel value:", X_train.min())
print("Maximum pixel value:", X_train.maax())

plt.imshow(X_train[0].squeeze(), cmaps="gray")
plt.title(f"Digits:{y_train[0]}")
plt.axis("off")
plt.show()

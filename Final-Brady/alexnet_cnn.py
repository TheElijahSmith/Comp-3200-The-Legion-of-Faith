import numpy as np
import matplotlib.pyplot as plt

import gzip
import struct
import urllib.request
from pathlib import Path


# Makes our random results reproducible
np.random.seed(42)

# Convolution code

def conv_forward(images, filters, biases):
    batch_size, height, width, input_channels = images.shape
    filter_height, filter_width, _, output_channels = filters.shape
    output_height = height - filter_height + 1
    output_width = width - filter_width + 1

    output = np.zeros(
        (batch_size, output_height, output_width, output_channels),
        dtype=np.float32
    )

    for row in range(filter_height):
        for col in range(filter_width):
            image_window = images[
                :,
                row:row + output_height,
                col:col + output_width,
                :
            ]
            output += np.einsum(
                "nhwc,co->nhwo",
                image_window,
                filters[row, col]
            )
    output += biases.reshape(1, 1, 1, output_channels)
    return output


def conv_backward(d_output, images, filters):
    batch_size, height, width, input_channels = images.shape
    filter_height, filter_width, _, output_channels = filters.shape

    output_height = height - filter_height + 1
    output_width = width - filter_width + 1

    d_images = np.zeros_like(images)
    d_filters = np.zeros_like(filters)
    d_biases = np.sum(d_output, axis=(0, 1, 2))

    for row in range(filter_height):
        for col in range(filter_width):
            image_window = images[
                :,
                row:row + output_height,
                col:col + output_width,
                :
            ]

            d_filters[row, col] = np.einsum(
                "nhwc,nhwo->co",
                image_window,
                d_output
            )
            d_images[
                :,
                row:row + output_height,
                col:col + output_width,
                :
            ] += np.einsum(
                "nhwo,co->nhwc",
                d_output,
                filters[row, col]
            )
    return d_images, d_filters, d_biases


# Relu Activatioon
def relu_forward(inputs):
    return np.maximum(0, inputs)

def relu_backward(d_output, inputs):
    return d_output * (inputs > 0)


# Max Pooling

def maxpool_forward(inputs, pool_size=2, stride=2):
    batch_size, height, width, channels = inputs.shape

    output_height = (height - pool_size) // stride + 1
    output_width = (width - pool_size) // stride + 1

    output = np.zeros(
        (batch_size, output_height, output_width, channels),
        dtype=inputs.dtype

    )

    max_indices = np.zeros(
        (batch_size, output_height, output_width, channels),
        dtype=np.int64
    )

    for row in range(output_height):
        for col in range (output_width):

            start_row = row * stride
            start_col = col * stride

            window = inputs[
                :,
                start_row:start_row + pool_size,
                start_col:start_col + pool_size,
                :
            ]
            flattened = window.reshape(
                batch_size, pool_size * pool_size, channels
            )

            max_indices[:, row, col, :] = np.argmax(
                flattened, axis=1
            )
            output[:, row, col, :] = np.max(
                flattened, axis=1
            )
    return output, max_indices


def maxpool_backward(d_output, max_indices, input_shape,
                     pool_size=2, stride=2):
    batch_size, height, width, channels = input_shape
    d_inputs = np.zeros(input_shape, dtype=np.float32)

    output_height = d_output.shape[1]
    output_width = d_output.shape[2]

    for row in range(output_height):
        for col in range(output_width):
            start_row = row * stride
            start_col = col * stride

            for index in range (pool_size * pool_size):
                local_row = index // pool_size
                local_col = index % pool_size
                mask = (max_indices[:, row, col, :] == index)

                d_inputs[
                    :,
                    start_row + local_row,
                    start_col + local_col,
                    :
                ] += d_output[:, row, col, :] * mask
    return d_inputs
            
            

# Flattening layer code

def flatten_forward(inputs):
    original_shape = inputs.shape

    flattened = inputs.reshape(inputs.shape[0], -1)
    return flattened, original_shape


def flatten_backward(d_output, original_shape):
    return d_output.reshape(original_shape)

# Fully connected (Dense) Layer

def dense_forward(inputs, weights, biases):
    output = np.dot(inputs, weights) + biases
    return output

def dense_backward(d_output, inputs, weights):
    d_inputs = np.dot(d_output, weights.T)
    d_weights = np.dot(inputs.T, d_output)
    d_biases = np.sum(d_output, axis=0)

    return d_inputs, d_weights, d_biases




# Softmax Activation
def softmax(inputs):
    shifted_inputs = inputs - np.max(inputs, axis=1, keepdims=True)
    exp_values = np.exp(shifted_inputs)
    probabilities = exp_values / np.sum(
          exp_values, axis=1, keepdims=True
    )

    return probabilities

def cross_entropy_loss(probabilities, labels):
    batch_size = probabilities.shape[0]

    correct_probabilities = probabilities[
        np.arange(batch_size), labels
    ]

    loss = -np.mean(np.log(correct_probabilities + 1e-9))
    return loss

def softmax_cross_entropy_backward(probabilities, labels):
    d_output = probabilities.copy()

    d_output[np.arange(len(labels)), labels] -= 1
    d_output /= len(labels)

    return d_output


# CNN Parameters

def initialize_parameters():
    conv1_filters = (
        np.random.rand(3, 3, 1, 8).astype(np.float32) * 0.1

    )
    conv1_biases = np.zeros(8, dtype=np.float32)
    conv2_filters = (
        np.random.rand(3, 3, 8, 16).astype(np.float32) * 0.1
    )
    conv2_biases = np.zeros(16, dtype=np.float32)

    dense1_weights = (
        np.random.rand(400, 64).astype(np.float32) * 0.05
    )
    dense1_biases = np.zeros(64, dtype=np.float32)

    dense2_weights = (
        np.random.rand(64, 10).astype(np.float32) * 0.05
    )
    dense2_biases = np.zeros(10, dtype=np.float32)

    return (
        conv1_filters, conv1_biases,
        conv2_filters, conv2_biases,
        dense1_weights, dense1_biases,
        dense2_weights, dense2_biases
    )

# Code to complete the CNN forward pass

def cnn_forward(images, parameters):
    (
        conv1_filters, conv1_biases,
        conv2_filters, conv2_biases,
        dense1_weights, dense1_biases,
        dense2_weights, dense2_biases
    ) = parameters

    conv1_output = conv_forward(
        images, conv1_filters, conv1_biases
    )
    relu1_output = relu_forward(conv1_output)
    pool1_output, pool1_indices = maxpool_forward(relu1_output)

    conv2_output = conv_forward(
        pool1_output, conv2_filters, conv2_biases
    )
    relu2_output = relu_forward(conv2_output)
    pool2_output, pool2_indices = maxpool_forward(relu2_output)
    flattened, original_shape = flatten_forward(pool2_output)

    dense1_output = dense_forward(
        flattened, dense1_weights, dense1_biases

    )
    dense1_relu = relu_forward(dense1_output)

    logits = dense_forward(
        dense1_relu, dense2_weights, dense2_biases
    )
    probabilities = softmax(logits)

    cache = (
        images,
        conv1_output, relu1_output, pool1_indices,
        pool1_output,
        conv2_output, relu2_output, pool2_indices,
        pool2_output, original_shape, flattened,
        dense1_output, dense1_relu, logits
    )

    return probabilities, cache





# CNN backward Pass


def cnn_backward(labels, probabilities, cache, parameters):

    (
        conv1_filters, conv1_biases,
        conv2_filters, conv2_biases,
        dense1_weights, dense1_biases,
        dense2_weights, dense2_biases
    ) = parameters

    (
        images,
        conv1_output, relu1_output, pool1_indices,
        pool1_output,
        conv2_output, relu2_output, pool2_indices,
        pool2_output, original_shape, flattened,
        dense1_output, dense1_relu, logits
    ) = cache

    # Backward through softmax and cross-entropy
    d_logits = softmax_cross_entropy_backward(
        probabilities, labels
    )

    # Backward through the second dense layer
    d_dense1_relu, d_dense2_weights, d_dense2_biases = dense_backward(
        d_logits, dense1_relu, dense2_weights
    )

    # Backward through ReLU
    d_dense1 = relu_backward(d_dense1_relu, dense1_output)

    # Backward through the first dense layer
    d_flattened, d_dense1_weights, d_dense1_biases = dense_backward(
        d_dense1, flattened, dense1_weights
    )

    # Backward through flattening
    d_pool2 = flatten_backward(d_flattened, original_shape)

    # Backward through second max pooling
    d_relu2 = maxpool_backward(
        d_pool2, pool2_indices, relu2_output.shape
    )

    # Backward through second ReLU
    d_conv2 = relu_backward(d_relu2, conv2_output)

    # Backward through second convolution
    d_pool1, d_conv2_filters, d_conv2_biases = conv_backward(
        d_conv2, pool1_output, conv2_filters
    )

    # Backward through first max pooling
    d_relu1 = maxpool_backward(
        d_pool1, pool1_indices, relu1_output.shape
    )

    # Backward through first ReLU
    d_conv1 = relu_backward(d_relu1, conv1_output)

    # Backward through first convolution
    d_images, d_conv1_filters, d_conv1_biases = conv_backward(
        d_conv1, images, conv1_filters
    )

    # Collect all gradients
    gradients = (
        d_conv1_filters, d_conv1_biases,
        d_conv2_filters, d_conv2_biases,
        d_dense1_weights, d_dense1_biases,
        d_dense2_weights, d_dense2_biases
    )

    return gradients



def update_parameters(parameters, gradients, learning_rate):
    for parameter, gradient in zip(parameters, gradients):
        parameter -= learning_rate * gradient

    return parameters



# Training the CNN

def train_model(X_train, y_train, parameters, epochs=3, batch_size=32, learning_rate=0.01):
    for epoch in range(epochs):
        indices = np.random.permutation(len(X_train))
        total_loss = 0.0
        total_images = 0

        for start in range(0, len(X_train), batch_size):

         batch_indices = indices[start:start + batch_size]
         images = X_train[batch_indices]
         labels = y_train[batch_indices]

         probabilities, cache = cnn_forward(images, parameters)
         loss = cross_entropy_loss(probabilities, labels)
         gradients = cnn_backward(
            labels, probabilities, cache, parameters
         )
         update_parameters(
            parameters, gradients, learning_rate
         )

         total_loss += loss * len(images)
         total_images += len(images)

         average_loss = total_loss / total_images

         print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"Loss: {average_loss:.4f}"
         )
    return parameters

def evaluate_model(X_test, y_test, parameters, batch_size=32):
    predictions = []
    for start in range(0, len(X_test), batch_size):
        images =X_test[start:start + batch_size]
        probabilities, cache = cnn_forward(images, parameters)
        batch_predictions = np.argmax(probabilities, axis=1)
        predictions.extend(batch_predictions)
    predictions = np.array(predictions)

    accuracy = np.mean(predictions == y_test) * 100

    return accuracy, predictions




# saving the trained CNN

def save_model(parameters, filename="alexnet_model.npz"):

    np.savez(
        filename,
        conv1_filters=parameters[0],
        conv1_biases=parameters[1],
        conv2_filters=parameters[2],
        conv2_biases=parameters[3],
        dense1_weights=parameters[4],
        dense1_biases=parameters[5],
        dense2_weights=parameters[6],
        dense2_biases=parameters[7]
    )

    print(f"Model saved to {filename}")

# loading a trained CNN

def load_model(filename="alexnet_model.npz"):

    saved_data = np.load(filename)

    parameters = (
        saved_data["conv1_filters"],
        saved_data["conv1_biases"],
        saved_data["conv2_filters"],
        saved_data["conv2_biases"],
        saved_data["dense1_weights"],
        saved_data["dense1_biases"],
        saved_data["dense2_weights"],
        saved_data["dense2_biases"]
    )

    print(f"Model loaded from {filename}")

    return parameters




# MNIST Dataset Loader

DATA_FOLDER = Path(__file__).resolve().parent / "data"
DATA_FOLDER.mkdir(exist_ok=True)

MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz"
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
        labels = np.frombuffer(file.read(), dtype=np.uint8)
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
print("Maximum pixel value:", X_train.max())

plt.imshow(X_train[0].squeeze(), cmap="gray")
plt.title(f"Digits:{y_train[0]}")
plt.axis("off")
plt.show()



# Testing the Convolution Layer

conv_filters = np.random.randn(3, 3, 1, 8).astype(np.float32) * 0.1
conv_biases = np.zeros(8, dtype=np.float32)
sample_images = X_train[:2]
conv_output = conv_forward(
    sample_images,
    conv_filters,
    conv_biases
)

print("\nConvolution test:")
print("Input shape:", sample_images.shape)
print("output shape:", conv_output.shape)

test_gradient = np.ones_like(conv_output)

d_images, d_filters, d_biases = conv_backward(
    test_gradient,
    sample_images,
    conv_filters
)

print("Input gradient shape:", d_images.shape)
print("Filter gradient shape:", d_filters.shape)
print("Bias gradient shape:", d_biases.shape)


# Testing Relu and Max Pooling

relu_output = relu_forward(conv_output)
print("\nReLU test:")
print("ReLU output shape:", relu_output.shape)
pool_output, pool_indices = maxpool_forward(relu_output)

print("\nMax pooling test:")
print("Pooling output shape:", pool_output.shape)
pool_gradient = np.ones_like(pool_output)

d_relu = maxpool_backward(
    pool_gradient,
    pool_indices,
    relu_output.shape
)

print("Pooling input gradient shape:", d_relu.shape)

d_conv = relu_backward(d_relu, conv_output)
print("Relu iinput gradient shapeL:", d_conv.shape)
print("\nPart 3 tests completed!")

# Testing the flattening and dense layers

flattened, original_shape = flatten_forward(pool_output)

print("\nFlattening test:")
print("Original shape:", original_shape)
print("Flattened shape:", flattened.shape)

dense_weights = (
    np.random.rand(flattened.shape[1], 64).astype(np.float32) * 0.01
)
dense_biases = np.zeros(64, dtype=np.float32)

dense_output = dense_forward(
    flattened,
    dense_weights,
    dense_biases
)

print("\nDense layer test:")
print("Dense output shape:", dense_output.shape)
dense_gradient = np.ones_like(dense_output)

d_flattened, d_dense_weights, d_dense_biases = dense_backward(
    dense_gradient,
    flattened,
    dense_weights
)

d_pool = flatten_backward(d_flattened, original_shape)


print("\nDense backward test:")
print("Input gradient shape:", d_pool.shape)
print("Weight gradient shape:", d_dense_weights.shape)
print("Bias gradient shape:", d_dense_biases.shape)

print("\nPart 4 tests completed!")


# Testing Softmax and Cross-Entropy

sample_logits = np.random.randn(2, 10).astype(np.float32)
sample_labels = np.array([3, 7])
sample_probabilities = softmax(sample_logits)

sample_loss = cross_entropy_loss(
    sample_probabilities,
    sample_labels
)

sample_gradient = softmax_cross_entropy_backward(
    sample_probabilities,
    sample_labels
)

print("\nSoftmax test:")
print("Probability shape:", sample_probabilities.shape)
print("Probability sums:", np.sum(sample_probabilities, axis=1))

print("\nCross-entropy test:")
print("Loss:", sample_loss)
print("Gradient shape:", sample_gradient.shape)

print("\nPart 5 tests completed!")


# Testing the CNN forward pass

parameters = initialize_parameters()
sample_images = X_train[:2]
predictions, cnn_cache = cnn_forward(
    sample_images,
    parameters
)

print("\nComplete CNN test:")
print("Prediction shape:", predictions.shape)
print("Predicted probabilities:")
print(predictions)

print("Probability sums:", np.sum(predictions, axis=1))

# Find the predicted digits
predicted_digits = np.argmax(predictions, axis=1)

print("Predicted digits:", predicted_digits)
print("Actual digits:", y_train[:2])

print("\nPart 6 tests completed!")

# Testing CNN backward pass

sample_images = X_train[:2]
sample_labels = y_train[:2]

predictions, cnn_cache = cnn_forward(
    sample_images,
    parameters
)

sample_loss = cross_entropy_loss(
    predictions,
    sample_labels
)

gradients = cnn_backward(
    sample_labels,
    predictions,
    cnn_cache,
    parameters
)

print("\nComplete CNN backward test:")
print("Loss:", sample_loss)

# Display the shape of every gradient
parameter_names = [
    "Conv1 filters",
    "Conv1 biases",
    "Conv2 filters",
    "Conv2 biases",
    "Dense1 weights",
    "Dense1 biases",
    "Dense2 weights",
    "Dense2 biases"
]

for name, gradient in zip(parameter_names, gradients):
    print(name, "gradient shape:", gradient.shape)

print("\nPart 7 tests completed!")



# Training the CNN

print("\nStarting CNN training!")


parameters = train_model(
    X_train,
    y_train,
    parameters,
    epochs=3,
    batch_size=32,
    learning_rate=0.01
)

print("\nTraining completed!")

# Evaluate the trained network
test_accuracy, test_predictions = evaluate_model(
    X_test,
    y_test,
    parameters
)

print("\nFinal Results:")
print(f"Test accuracy: {test_accuracy:.2f}%")

# Display a few predictions
print("\nSample predictions:")

for i in range(10):
    print(
        f"Actual digit: {y_test[i]} | "
        f"Predicted digit: {test_predictions[i]}"
    )

print("\nPart 8 completed!")


# Save and load the CNN

print("\nSaving trained model...")

save_model(parameters)

print("\nLoading trained model...")

loaded_parameters = load_model()

# Test the loaded model
loaded_accuracy, loaded_predictions = evaluate_model(
    X_test,
    y_test,
    loaded_parameters
)

print(f"Loaded model accuracy: {loaded_accuracy:.2f}%")

print("\nPart 9 completed!")
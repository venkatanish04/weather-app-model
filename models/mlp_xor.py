
import numpy as np

# XOR Dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

Y = np.array([
    [0],
    [1],
    [1],
    [0]
])

# Initialize weights and biases
np.random.seed(42)

W1 = np.random.randn(2, 2)
B1 = np.zeros((1, 2))

W2 = np.random.randn(2, 1)
B2 = np.zeros((1, 1))

# Sigmoid activation function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Derivative of sigmoid
def sigmoid_derivative(x):
    return x * (1 - x)


# Training
lr = 0.5
epochs = 20000

for epoch in range(epochs):

    # Forward Propagation
    Z1 = np.dot(X, W1) + B1
    A1 = sigmoid(Z1)

    Z2 = np.dot(A1, W2) + B2
    A2 = sigmoid(Z2)

    # Calculate Error
    error = Y - A2

    # Backpropagation
    d_output = error * sigmoid_derivative(A2)

    error_hidden = np.dot(d_output, W2.T)

    d_hidden = error_hidden * sigmoid_derivative(A1)

    # Update weights and biases
    W2 += lr * np.dot(A1.T, d_output)
    B2 += lr * np.sum(d_output, axis=0, keepdims=True)

    W1 += lr * np.dot(X.T, d_hidden)
    B1 += lr * np.sum(d_hidden, axis=0, keepdims=True)


print("XOR GATE USING MLP")
print("------------------")
print("X1 X2 | Target | Predicted")

for i in range(len(X)):

    z1 = np.dot(X[i], W1) + B1
    a1 = sigmoid(z1)

    z2 = np.dot(a1, W2) + B2
    a2 = sigmoid(z2)

    prediction = 1 if a2[0][0] >= 0.5 else 0

    print(
        f"{X[i][0]}  {X[i][1]}  |"
        f"   {Y[i][0]}    |"
        f"    {prediction}"
    )

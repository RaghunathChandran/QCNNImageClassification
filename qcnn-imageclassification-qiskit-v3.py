import numpy as np
from qiskit.primitives import Estimator
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterVector
from scipy.optimize import Adam  # simple optimizer

# Softmax utility
def softmax(logits):
    logits = np.array(logits)
    if logits.ndim == 1:
        logits = logits.reshape(1, -1)
    e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)

# Function to run estimator and get expectation values
def run_estimator(estimator, circuit, observables, parameter_values):
    jobs = estimator.run([(circuit, obs, vals)
                          for obs, vals in zip(observables, parameter_values)])
    results = jobs.result()
    # Extract evs from results
    expectations = [pub.data.evs.item() for pub in results]
    return np.array(expectations)

# Loss: cross-entropy
def cross_entropy_loss(preds, labels):
    epsilon = 1e-10
    preds = np.clip(preds, epsilon, 1.0 - epsilon)
    return -np.sum(labels * np.log(preds)) / preds.shape[0]

# One-hot encoder
def one_hot(labels, num_classes):
    labels = labels.astype(int)
    labels_onehot = np.zeros((labels.size, num_classes))
    labels_onehot[np.arange(labels.size), labels] = 1.0
    return labels_onehot

# Training function
def train_qcnn(
    circuit,
    x_train,
    y_train,
    x_params,
    weight_params,
    observables,
    epochs=10,
    batch_size=8,
    learning_rate=0.01
):
    n_samples = x_train.shape[0]
    num_classes = int(np.max(y_train)) + 1  # 🔥 total number of classes

    # Initialize parameters randomly
    theta = np.random.randn(len(weight_params)) * 0.1

    estimator = Estimator()

    # Simple Adam optimizer
    optimizer = Adam(theta, lr=learning_rate)

    for epoch in range(epochs):
        perm = np.random.permutation(n_samples)
        x_shuf = x_train[perm]
        y_shuf = y_train[perm]
        epoch_loss = 0.0

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            xb = x_shuf[start:end]
            yb = y_shuf[start:end]

            # One-hot encode labels
            y_onehot = one_hot(yb, num_classes)

            # Prepare parameter values for estimator
            parameter_values = []
            for sample in xb:
                param_dict = {}
                for i, p in enumerate(x_params):
                    param_dict[p] = sample[i]
                for i, p in enumerate(weight_params):
                    param_dict[p] = theta[i]
                parameter_values.append(param_dict)

            # Compute expectations
            expectations = []
            for param_set in parameter_values:
                job = estimator.run([(circuit, obs, param_set) for obs in observables])
                res = job.result()
                evs = [pub.data.evs.item() for pub in res]
                expectations.append(evs)
            expectations = np.array(expectations)

            # Softmax for probabilities
            probs = softmax(expectations)

            # Compute loss
            loss = cross_entropy_loss(probs, y_onehot)
            epoch_loss += loss

            # Compute gradient (numerical)
            grad = np.zeros_like(theta)
            eps = 1e-3
            for i in range(len(theta)):
                theta[i] += eps
                plus_exp = []
                for param_set in parameter_values:
                    param_set[weight_params[i]] += eps
                    job = estimator.run([(circuit, obs, param_set) for obs in observables])
                    res = job.result()
                    plus_exp.append([pub.data.evs.item() for pub in res])
                theta[i] -= eps

                theta[i] -= eps
                minus_exp = []
                for param_set in parameter_values:
                    param_set[weight_params[i]] -= eps
                    job = estimator.run([(circuit, obs, param_set) for obs in observables])
                    res = job.result()
                    minus_exp.append([pub.data.evs.item() for pub in res])
                theta[i] += eps

                plus_probs = softmax(np.array(plus_exp))
                minus_probs = softmax(np.array(minus_exp))
                grad[i] = np.sum((plus_probs - minus_probs) * (probs - y_onehot)) / (2 * eps)

            # Update weights
            theta -= learning_rate * grad

        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f}")

    return theta

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp

def build_qcnn(
    num_qubits: int,
    num_features: int,
    num_classes: int
):
    """
    Build a simple Quantum Convolutional Neural Network (QCNN) circuit.
    - num_qubits: number of qubits
    - num_features: number of input features
    - num_classes: number of classes (used for observables)
    """

    # Input feature parameters (x_params) and trainable weights (theta)
    x_params = ParameterVector("x", num_features)
    weight_params = ParameterVector("theta", num_qubits * 3)  # simple design: 3 params per qubit

    qc = QuantumCircuit(num_qubits)

    # ==== Encoding layer ====
    for i in range(num_features):
        qc.ry(x_params[i], i % num_qubits)

    # ==== Convolution layer ====
    idx = 0
    for q in range(num_qubits):
        qc.ry(weight_params[idx], q); idx += 1
        qc.rz(weight_params[idx], q); idx += 1
        qc.ry(weight_params[idx], q); idx += 1

    # Add simple entanglement
    for i in range(0, num_qubits - 1, 2):
        qc.cx(i, i+1)
    for i in range(1, num_qubits - 1, 2):
        qc.cx(i, i+1)

    # ==== Pooling (simple) ====
    # Example: measure parity via Pauli Z ops on each qubit
    observables = [SparsePauliOp(f"Z{i}") for i in range(num_qubits)]

    return qc, x_params, weight_params, observables


import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp

#from qiskit.primitives import Estimator

from qiskit_aer import Aer

simulator = Aer.get_backend("aer_simulator")
#simulator = Aer.get_backend("aer_simulator")

# ===========================
# Utility functions
# ===========================

def softmax(logits):
    logits = np.array(logits)
    if logits.ndim == 1:
        logits = logits.reshape(1, -1)
    e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)

def cross_entropy_loss(preds, labels):
    epsilon = 1e-10
    preds = np.clip(preds, epsilon, 1.0 - epsilon)
    return -np.sum(labels * np.log(preds)) / preds.shape[0]

def one_hot(labels, num_classes):
    labels = labels.astype(int)
    labels_onehot = np.zeros((labels.size, num_classes))
    labels_onehot[np.arange(labels.size), labels] = 1.0
    return labels_onehot

def run_estimator(estimator, circuit, observables, parameter_values):
    """Run estimator and return expectations."""
    jobs = estimator.run([(circuit, obs, vals) for obs, vals in zip(observables, parameter_values)])
    results = jobs.result()
    expectations = [pub.data.evs.item() for pub in results]
    return np.array(expectations)

# ===========================
# QCNN Circuit Builder
# ===========================

def build_qcnn(num_qubits, num_features, num_classes):
    x_params = ParameterVector("x", num_features)
    weight_params = ParameterVector("theta", num_qubits * 3)

    qc = QuantumCircuit(num_qubits)

    # Encoding
    for i in range(num_features):
        qc.ry(x_params[i], i % num_qubits)

    # Convolution
    idx = 0
    for q in range(num_qubits):
        qc.ry(weight_params[idx], q); idx += 1
        qc.rz(weight_params[idx], q); idx += 1
        qc.ry(weight_params[idx], q); idx += 1

    # Entanglement
    for i in range(0, num_qubits - 1, 2):
        qc.cx(i, i + 1)
    for i in range(1, num_qubits - 1, 2):
        qc.cx(i, i + 1)

    #observables = [SparsePauliOp(f"Z{i}") for i in range(num_qubits)]
    observables = build_observables(num_qubits, num_classes)
    return qc, x_params, weight_params, observables
'''
def build_observables(num_qubits):
    observables = []
    for i in range(num_qubits):
        label = ["I"] * num_qubits
        label[i] = "Z"
        observables.append(SparsePauliOp("".join(label)))
    return observables
'''
def build_observables(num_qubits, num_classes):
    observables = []
    for i in range(num_classes):
        label = ["I"] * num_qubits
        # Just a trivial mapping: cycle Zs through qubits
        label[i % num_qubits] = "Z"
        observables.append(SparsePauliOp("".join(label)))
    return observables
# ===========================
# Training Loop
# ===========================
import numpy as np

def train_qcnn(
    circuit,
    x_train,
    y_train,
    x_params,
    weight_params,
    observables,
    epochs=5,
    batch_size=8,
    learning_rate=0.01
):
    """
    Train a Quantum Convolutional Neural Network (QCNN) using a manual simulator-based
    estimator (no qiskit-machine-learning).
    """
    n_samples = x_train.shape[0]
    num_classes = int(np.max(y_train)) + 1
    theta = np.random.randn(len(weight_params)) * 0.1  # Initialize weights

    for epoch in range(epochs):
        # Shuffle dataset
        perm = np.random.permutation(n_samples)
        x_shuf = x_train[perm]
        y_shuf = y_train[perm]

        epoch_loss = 0.0
        steps_per_epoch = int(np.ceil(n_samples / batch_size))

        for step in range(steps_per_epoch):
            start = step * batch_size
            end = min(start + batch_size, n_samples)

            xb = x_shuf[start:end]
            yb = y_shuf[start:end]

            # One-hot encode labels
            labels_onehot = np.zeros((len(yb), num_classes))
            for i, lbl in enumerate(yb):
                labels_onehot[i, int(lbl)] = 1.0

            # Prepare parameter sets for batch
            parameter_values = []
            for sample in xb:
                param_dict = {p: v for p, v in zip(x_params, sample)}
                param_dict.update({p: v for p, v in zip(weight_params, theta)})
                parameter_values.append(param_dict)

            # Compute expectations
            expectations = run_estimator(circuit, observables, parameter_values)

            # Softmax
            probs = softmax(expectations)

            # Loss (cross-entropy)
            loss = -np.mean(np.sum(labels_onehot * np.log(probs + 1e-10), axis=1))
            epoch_loss += loss

            # Backprop (finite-difference gradient)
            grads = np.zeros_like(theta)
            eps = 1e-2
            for i in range(len(theta)):
                theta_eps = np.copy(theta)

                # +eps
                theta_eps[i] += eps
                parameter_values_plus = []
                for sample in xb:
                    param_dict = {p: v for p, v in zip(x_params, sample)}
                    param_dict.update({p: v for p, v in zip(weight_params, theta_eps)})
                    parameter_values_plus.append(param_dict)
                probs_plus = softmax(run_estimator(circuit, observables, parameter_values_plus))
                loss_plus = -np.mean(np.sum(labels_onehot * np.log(probs_plus + 1e-10), axis=1))

                # -eps
                theta_eps[i] -= 2 * eps
                parameter_values_minus = []
                for sample in xb:
                    param_dict = {p: v for p, v in zip(x_params, sample)}
                    param_dict.update({p: v for p, v in zip(weight_params, theta_eps)})
                    parameter_values_minus.append(param_dict)
                probs_minus = softmax(run_estimator(circuit, observables, parameter_values_minus))
                loss_minus = -np.mean(np.sum(labels_onehot * np.log(probs_minus + 1e-10), axis=1))

                grads[i] = (loss_plus - loss_minus) / (2 * eps)

            # Gradient descent update
            theta -= learning_rate * grads
            theta = np.asarray(theta).flatten()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss / steps_per_epoch:.4f}")

    return theta, circuit, x_params, weight_params, observables

def compute_expectation(circuit, observable, parameter_dict):
    """Compute expectation value of an observable using statevector simulation."""
    # Bind parameters
    bound_circuit = circuit.assign_parameters(parameter_dict, inplace=False)
    backend = Aer.get_backend('aer_simulator')
    backend.set_options(method='statevector')
    # Get statevector
    t_qc = transpile(bound_circuit, backend)
    result = backend.run(t_qc, shots=0).result()
    state = result.get_statevector()

    # Compute expectation manually
    obs_matrix = observable.to_matrix()
    exp_val = np.vdot(state, obs_matrix @ state).real
    return exp_val


def run_estimator(circuit, observables, param_dicts):
    """Run expectation calculations for a batch of parameter dictionaries."""
    expectations = []
    for p_dict in param_dicts:
        vals = [compute_expectation(circuit, obs, p_dict) for obs in observables]
        expectations.append(vals)
    return np.array(expectations)

# ===========================
# Prediction & Evaluation
# ===========================

def predict_qcnn(circuit, x_data, theta, x_params, weight_params, observables):
    """Generate predictions for all samples."""
    param_dicts = []
    for x in x_data:
        param_dict = {p: v for p, v in zip(x_params, x)}
        param_dict.update({p: v for p, v in zip(weight_params, theta)})
        param_dicts.append(param_dict)

    logits = run_estimator(circuit, observables, param_dicts)
    probs = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)
    y_pred = np.argmax(probs, axis=1)
    return y_pred, probs


def evaluate_qcnn(circuit, x_data, y_true, theta, x_params, weight_params, observables):
    """Evaluate QCNN classification accuracy."""
    y_pred, _ = predict_qcnn(circuit, x_data, theta, x_params, weight_params, observables)
    accuracy = np.mean(y_pred == y_true)
    print(f"Accuracy: {accuracy*100:.2f}%")
    return accuracy

# ===========================
# Dataset Loader
# ===========================

def extract_dataset(dataset):
    images, labels = [], []
    for image_batch, label_batch in dataset:
        images.append(image_batch.numpy())
        labels.append(label_batch.numpy())
    images = np.concatenate(images, axis=0)
    labels = np.concatenate(labels, axis=0)
    return images, labels

# ===========================
# Main Script
# ===========================

def main():
    IMG_WIDTH, IMG_HEIGHT = 4, 4
    BATCH_SIZE = 32
    train_dir = "devdata/train"
    val_dir = "devdata/validation"

    # Load datasets
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        train_dir, labels="inferred", label_mode="int",
        image_size=(IMG_HEIGHT, IMG_WIDTH), batch_size=BATCH_SIZE
    )
    val_dataset = tf.keras.utils.image_dataset_from_directory(
        val_dir, labels="inferred", label_mode="int",
        image_size=(IMG_HEIGHT, IMG_WIDTH), batch_size=BATCH_SIZE
    )

    x_train, y_train = extract_dataset(train_dataset)
    x_val, y_val = extract_dataset(val_dataset)

    x_train = x_train.reshape(x_train.shape[0], -1) / 255.0
    x_val = x_val.reshape(x_val.shape[0], -1) / 255.0

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_val = scaler.transform(x_val)

    # PCA to reduce dimensionality
    n_components = 4  # match num_qubits
    pca = PCA(n_components=n_components)
    x_train_pca = pca.fit_transform(x_train)
    x_val_pca = pca.transform(x_val)

    num_qubits = n_components
    num_classes = int(np.max(y_train)) + 1

    qc, x_params, weight_params, observables = build_qcnn(
        num_qubits=num_qubits, num_features=n_components, num_classes=num_classes
    )

    theta = train_qcnn(
        circuit=qc, x_train=x_train_pca, y_train=y_train,
        x_params=x_params, weight_params=weight_params,
        observables=observables, 
        epochs=2, batch_size=8, learning_rate=0.01
    )

    accuracy = evaluate_qcnn(
        circuit=qc, x_data=x_val_pca, y_true=y_val, theta=theta,
        x_params=x_params, weight_params=weight_params,
        observables=observables
    )
    print(f"Validation Accuracy: {accuracy*100:.2f}%")



if __name__ == "__main__":
    main()

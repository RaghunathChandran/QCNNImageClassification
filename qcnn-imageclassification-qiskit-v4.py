import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp

from qiskit.circuit import ParameterExpression
from qiskit_aer import Aer
from datetime import datetime

simulator = Aer.get_backend("aer_simulator")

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
    print(f"Training QCNN with {n_samples} samples, {num_classes} classes, {len(weight_params)} parameters, {epochs} epochs, Start time {datetime.now()}")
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

        print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss / steps_per_epoch:.4f}, Epoch endtime: {datetime.now()}")
    print("Training complete. End time:", datetime.now())
    return theta, circuit, x_params, weight_params, observables


# ===========================
# Prediction & Evaluation
# ===========================

def predict_qcnn(circuit, x_data, theta, x_params, weight_params, observables, estimator):
    all_probs = []
    for sample in x_data:
        param_dict = {p: v for p, v in zip(x_params, sample)}
        param_dict.update({p: t for p, t in zip(weight_params, theta)})
        #job = estimator.run([(circuit, obs, param_dict) for obs in observables])
        expectations = run_estimator(circuit, observables, param_dict)
        #res = job.result()
        #expectations = np.array([pub.data.evs.item() for pub in res])
        probs = softmax(expectations)
        all_probs.append(probs.flatten())
    all_probs = np.array(all_probs)
    predictions = np.argmax(all_probs, axis=1)
    return predictions, all_probs

def to_scalar(val):
    """Safely extract scalar values for parameter binding."""
    if isinstance(val, ParameterExpression):
        return val  # leave symbolic parameters as-is
    arr = np.asarray(val)
    if arr.size == 1:
        return float(arr.flatten()[0])
    raise ValueError(f"Unexpected non-scalar value for parameter: {val}")

def evaluate_qcnn(circuit, x_data, y_data, theta, x_params, weight_params, observables):
    """Evaluate QCNN accuracy on a dataset."""
    backend = Aer.get_backend('aer_simulator')
    correct = 0
    total = len(y_data)

    for xi, yi in zip(x_data, y_data):
        #print("DEBUG weight_params:", weight_params)
        #print("DEBUG theta shape:", theta[0].shape)
        #for i, (p, v) in enumerate(zip(weight_params, theta[0])):
        #    print(f"Param {i}: {p}, value: {v}, shape: {np.shape(v)}")
        # Bind feature params and weights
        #param_dict = {p: val for p, val in zip(x_params, xi)}
        #param_dict.update({p: val for p, val in zip(weight_params, theta)})
        param_dict = {p: float(val) for p, val in zip(x_params, xi)}
        param_dict.update({p: float(val) for p, val in zip(weight_params, theta[0])})
        #param_dict.update({p: float(np.ravel(val)[0]) for p, val in zip(weight_params, theta)})
        #param_dict.update({p: float(val.item()) if np.ndim(val) > 0 else float(val)
        #           for p, val in zip(weight_params, theta)})
        #param_dict.update({p: float(np.asarray(val).flatten()[0]) for p, val in zip(weight_params, theta)})
        #param_dict.update({p: to_scalar(val) for p, val in zip(weight_params, theta)})

        bound_circuit = circuit.assign_parameters(param_dict)

        # Compute expectation values
        expectations = []
        state = Statevector.from_instruction(bound_circuit)
        for obs in observables:
            #job = backend.run(bound_circuit.measure_all(inplace=False), shots=1024)
            #counts = job.result().get_counts()
            # Simple estimate: treat counts as <Z> for qubit obs
            '''
            exp = 0
            for bitstr, cnt in counts.items():
                z = 1 if bitstr[::-1][obs.paulis[0]._z[0]] == '0' else -1
                exp += z * cnt
            exp /= 1024
            '''
            exp = state.expectation_value(obs).real
            expectations.append(exp)
        
        #state = Statevector.from_instruction(bound_circuit)
        #exp = np.real(state.expectation_value(obs))
        #expectations.append(exp)
        # Softmax over class logits
        probs = np.exp(expectations) / np.sum(np.exp(expectations))
        pred = np.argmax(probs)
        if pred == yi:
            correct += 1

    accuracy = correct / total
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
    train_dir = "dataset/train"
    val_dir = "dataset/validation"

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
        epochs=30, batch_size=8, learning_rate=0.02
    )

    accuracy = evaluate_qcnn(
        circuit=qc, x_data=x_val_pca, y_data=y_val, theta=theta,
        x_params=x_params, weight_params=weight_params,
        observables=observables
    )
    print(f"Validation Accuracy: {accuracy*100:.2f}%")

def compute_expectation(circuit, observable, parameter_dict, shots=1024):
    """Compute expectation value of an observable by simulation using backend.run()."""
    # Bind parameters (Qiskit 2.x uses assign_parameters)
    bound_circuit = circuit.assign_parameters(parameter_dict, inplace=False)

    # Save statevector
    bound_circuit = bound_circuit.copy()
    bound_circuit.save_statevector()

    # Run the circuit
    job = simulator.run(bound_circuit, shots=shots)
    result = job.result()
    statevector = result.get_statevector(bound_circuit)

    # Compute expectation
    exp_val = np.real(Statevector(statevector).expectation_value(observable))
    return exp_val

def run_estimator(circuit, observables, parameter_values):
    expectations = []
    for param_set in parameter_values:
        vals = [compute_expectation(circuit, obs, param_set) for obs in observables]
        expectations.append(vals)
    return np.array(expectations)



if __name__ == "__main__":
    main()

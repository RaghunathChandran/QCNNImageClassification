# qcnn_image_classification_qiskit2.py
# Run: python qcnn_image_classification_qiskit2.py
# Requirements:
#   pip install qiskit==2.1.2 qiskit-algorithms tensorflow scikit-learn numpy

import os
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, accuracy_score
from time import time

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
#from qiskit.primitives import EstimatorV2 as Estimator
from qiskit_aer.primitives import EstimatorV2 as Estimator
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms.gradients import ParamShiftEstimatorGradient

# gradient helper (param-shift) - try both package paths for compatibility
#try:
#    from qiskit_algorithms.gradients import ParamShiftEstimatorGradient
#except Exception:
    # older path fallback
#    from qiskit.algorithms.gradients import ParamShiftEstimatorGradient

# -------------------------
# DATA / HYPERPARAMETERS
# -------------------------
IMG_WIDTH = 4
IMG_HEIGHT = 4
BATCH_SIZE = 8      # small for faster runs
EPOCHS = 6
LR = 0.2            # learning rate for SGD
N_COMPONENTS = 8    # PCA components = number of qubits (set small for testing)

train_dir = "devdata/train"
val_dir = "devdata/validation"


# -------------------------
# DATA UTILITIES
# -------------------------
def extract_dataset(dataset):
    images, labels = [], []
    for img_batch, lbl_batch in dataset:
        images.append(img_batch.numpy())
        labels.append(lbl_batch.numpy())
    if len(images) == 0:
        return np.zeros((0, IMG_HEIGHT, IMG_WIDTH, 3)), np.zeros((0,))
    images = np.concatenate(images, axis=0)
    labels = np.concatenate(labels, axis=0)
    return images, labels


def load_and_preprocess():
    # load tf datasets
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, labels='inferred', label_mode='int', image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE, shuffle=False
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir, labels='inferred', label_mode='int', image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE, shuffle=False
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)
    print("Classes:", class_names)

    x_train, y_train = extract_dataset(train_ds)
    x_val, y_val = extract_dataset(val_ds)

    x_train = x_train.reshape(x_train.shape[0], -1) / 255.0
    x_val = x_val.reshape(x_val.shape[0], -1) / 255.0

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)

    pca = PCA(n_components=N_COMPONENTS)
    x_train_pca = pca.fit_transform(x_train_scaled)
    x_val_pca = pca.transform(x_val_scaled)

    print(f"PCA -> {N_COMPONENTS} components (qubits). Train samples: {x_train_pca.shape[0]}, Val samples: {x_val_pca.shape[0]}")
    return x_train_pca, y_train, x_val_pca, y_val, class_names, num_classes


# -------------------------
# QCNN CIRCUIT (toy) -- pure Qiskit
# -------------------------
def qcnn_block_indices(n_qubits, block_idx):
    """Return a simple pattern of parameter indices for a block (toy convolution-like)."""
    # This function only helps name parameters; actual parameter objects created later.
    return [f"theta_{block_idx}_{i}" for i in range(n_qubits)]


def build_qcnn_circuit(n_qubits, n_blocks=2):
    """Return (circuit, input_params, weight_params_list)"""
    qc = QuantumCircuit(n_qubits)
    # input parameters
    x_params = [Parameter(f"x_{i}") for i in range(n_qubits)]

    # encode inputs into RY
    for i, p in enumerate(x_params):
        qc.ry(p, i)

    # weight parameters
    weight_params = []
    for b in range(n_blocks):
        # create one parameter per qubit for this block
        block_params = [Parameter(f"theta_{b}_{i}") for i in range(n_qubits)]
        weight_params.extend(block_params)

        # simple convolution-like entangling pattern
        for i in range(0, n_qubits - 1, 2):
            qc.ry(block_params[i], i)
            qc.cz(i, i + 1)
        for i in range(1, n_qubits, 2):
            qc.ry(block_params[i], i)

    return qc, x_params, weight_params


def build_observables(n_qubits, num_classes):
    """Create one simple observable per class: sum of single-qubit Z on all qubits (same for each class).
       For variety we flip signs per class to create class-specific linear readouts.
    """
    observables = []
    for k in range(num_classes):
        paulis = []
        coeffs = []
        for q in range(n_qubits):
            label = ''.join(['Z' if i == q else 'I' for i in range(n_qubits)])
            paulis.append(label)
            # alternate sign to create different linear readouts
            coeffs.append(1.0 if ((q + k) % 2 == 0) else -1.0)
        observables.append(SparsePauliOp.from_list(list(zip(paulis, coeffs))))
    return observables


# -------------------------
# HELPER: softmax & loss
# -------------------------
def softmax(logits):
    """Numerically stable softmax that works for 1D or 2D arrays."""
    logits = np.atleast_2d(logits)  # Ensure 2D
    e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)

'''
def softmax(logits):
    e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)
'''

def cross_entropy_loss(probs, labels_onehot):
    # probs shape (batch, n_classes)
    # labels_onehot shape (batch, n_classes)
    eps = 1e-12
    return -np.mean(np.sum(labels_onehot * np.log(probs + eps), axis=1))


# -------------------------
# TRAINING PROCEDURE - custom
# -------------------------

def train_qcnn(x_train, y_train, x_val, y_val, class_names, n_qubits, num_classes,
               n_blocks=2, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR):

    # Build circuit, params, observables
    circuit, x_params, weight_params = build_qcnn_circuit(n_qubits, n_blocks=n_blocks)
    observables = build_observables(n_qubits, num_classes)

    estimator = Estimator()  # EstimatorV2 primitive
    grad_calc = ParamShiftEstimatorGradient(estimator)  # uses parameter-shift rule

    n_weights = len(weight_params)
    # initialize theta
    theta = np.random.normal(scale=0.1, size=(n_weights,))

    n_samples = x_train.shape[0]
    steps_per_epoch = max(1, n_samples // batch_size)

    print("Training settings:", {"n_qubits": n_qubits, "n_weights": n_weights, "epochs": epochs, "batch_size": batch_size})

    for ep in range(epochs):
        t0 = time()
        # shuffle
        perm = np.random.permutation(n_samples)
        x_shuf = x_train[perm]
        y_shuf = y_train[perm]
        print(f"Found {num_classes} classes: {class_names}")
        print(f"Label indices in y_train: min={y_train.min()}, max={y_train.max()}")
        epoch_loss = 0.0
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            print("Batch from", start, "to", end)
            xb = x_shuf[start:end]
            yb = y_shuf[start:end]
            print(xb)
            print(yb)

            # Skip empty batches just in case
            if xb.shape[0] == 0:
             continue
            '''
        for step in range(steps_per_epoch):
            start = step * batch_size
            end = start + batch_size
            xb = x_shuf[start:end]
            yb = y_shuf[start:end]
            '''
            # build parameter_values list for estimator: one per sample
            parameter_values = []
            for sample in xb:
                # combine feature params then theta params into one list (order must match Parameter objects in circuit)
                vals = list(sample.tolist()) + list(theta.tolist())
                parameter_values.append(vals)

            # run estimator: returns expectations per circuit, per observable
            # EstimatorV2.run signature: run(circuits, observables, parameter_values=..., options=...)
            #job = estimator.run([circuit] * len(parameter_values), observables, parameter_values=parameter_values)
            #result = job.result()
            #pubs = [ (circuit, observable, pv) for observable, pv in zip(observables, parameter_values)
            #]
            #job = estimator.run(pubs)
            #result = job.result()
            #print(result.data)
            # result.values shape: (n_circuits, n_observables) — cast to numpy
            #expectations = np.array(result.values)  # (batch, num_classes)

            #result = estimator.run(pubs).result()
            #print(result)
            #expectations = np.array(result)  # (batch, num_classes)

            expectations = run_estimator(estimator, circuit, observables, parameter_values)

            # compute probs, loss
            probs = softmax(expectations)
            # labels onehot
            labels_onehot = np.zeros_like(probs)
            for i, lbl in enumerate(yb):
                labels_onehot[i, lbl] = 1.0

            loss = cross_entropy_loss(probs, labels_onehot)
            epoch_loss += loss

            # compute dL/dE (batch, num_classes) where E are expectation outputs
            dL_dE = (probs - labels_onehot) / xb.shape[0]  # mean over batch in gradient step

            # compute gradients dE/dtheta with param-shift
            # grad_calc.run(circuits, observables, parameter_values, parameters=weight_params)
            grad_job = grad_calc.run([circuit] * len(parameter_values), observables, parameter_values=parameter_values, parameters=weight_params)
            grad_res = grad_job.result()

            # grad_res.gradients: depending on Qiskit version structure; we'll try to interpret sensibly.
            # Many versions return array of shape (n_circuits, n_observables, n_parameters)
            # Fallbacks are handled below.
            grads = None
            try:
                grads = np.array(grad_res.gradients)  # (batch, num_obs, n_params)
            except Exception:
                # older versions may store as .values or direct array
                try:
                    grads = np.array(grad_res)  # hope it's already the array
                except Exception:
                    raise RuntimeError("Unexpected gradient result format; inspect grad_res object")

            # Ensure shape is (batch, num_classes, n_weights)
            if grads.ndim == 3:
                pass
            elif grads.ndim == 2:
                # maybe (batch, n_params) for single observable; expand
                grads = grads[:, np.newaxis, :]
            else:
                raise RuntimeError(f"Unexpected grads ndim: {grads.ndim}")

            # Now compute gradient of loss w.r.t theta:
            # dL/dtheta = sum_k (dL/dE_k * dE_k/dtheta) for each sample; then average over batch.
            # grads: (batch, num_classes, n_weights)
            # dL_dE: (batch, num_classes)
            # We perform: for each sample i: grad_i = sum_k dL_dE[i,k] * grads[i,k,:]
            batch_grads = np.einsum('bk,bkp->p', dL_dE, grads)  # produces (n_weights,)
            # Update theta (SGD)
            theta = theta - lr * batch_grads

        epoch_loss /= steps_per_epoch
        t1 = time()
        print(f"Epoch {ep+1}/{epochs} loss={epoch_loss:.4f} time={t1-t0:.1f}s")

    # after training, evaluate on validation set
    # prepare all validation parameter values
    val_param_vals = [list(sample) + list(theta) for sample in x_val]
    res = estimator.run([circuit] * len(val_param_vals), observables, parameter_values=val_param_vals).result()
    
    val_expect = np.array(res.values)  # (n_val, num_classes)
    val_preds = np.argmax(val_expect, axis=1)

    val_acc = accuracy_score(y_val, val_preds)
    print(f"\nValidation accuracy: {val_acc:.4f}")
    print("\nClassification report:")
    print(classification_report(y_val, val_preds, target_names=class_names))

    return theta, circuit, x_params, weight_params, observables
'''
def train_qcnn(x_train, y_train, circuit, params, observables, 
               estimator: Estimator, epochs=5, batch_size=8):
    """
    x_train: np.ndarray of shape (n_samples, n_features)
    y_train: np.ndarray of labels (0..num_classes-1)
    """
    n_samples = x_train.shape[0]
    num_classes = len(np.unique(y_train))
    theta = np.random.randn(len(params))  # Trainable parameters

    for epoch in range(epochs):
        # Shuffle dataset
        perm = np.random.permutation(n_samples)
        x_shuf = x_train[perm]
        y_shuf = y_train[perm]
        
        epoch_loss = 0.0
        
        # Batching loop
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            xb = x_shuf[start:end]
            yb = y_shuf[start:end]

            if xb.shape[0] == 0:
                continue

            # Build circuits for the batch
            circuits_batch = []
            params_batch = []
            obs_batch = []

            for i in range(xb.shape[0]):
                qc = circuit.bind_parameters({p: float(v) for p, v in zip(params, theta)})
                circuits_batch.append(qc)
                obs_batch.append(observables)
                params_batch.append(theta)

            # Run estimator
            expectations = run_estimator(estimator, circuits_batch, obs_batch, params_batch)

            # Reshape to (batch, num_classes)
            expectations = expectations.reshape(-1, num_classes)
            probs = softmax(expectations)

            # One-hot encode labels
            labels_onehot = np.zeros((yb.shape[0], num_classes))
            for i, lbl in enumerate(yb):
                labels_onehot[i, int(lbl)] = 1.0

            # Cross-entropy loss
            loss = -np.sum(labels_onehot * np.log(probs + 1e-9)) / yb.shape[0]
            epoch_loss += loss
        
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f}")
    
    return theta, circuit, params, observables
'''
def run_estimator(estimator, circuit, observables, parameter_values):
    """Run estimator and extract expectation values for both V1 and V2 APIs."""
    if "EstimatorV2" in str(type(estimator)):
        # V2 API
        pubs = [
            (circuit, obs, pv)
            for obs, pv in zip(observables, parameter_values)
        ]
        job = estimator.run(pubs)
        result = job.result()  # PrimitiveResult

        # Extract evs (expectation values) from each PubResult
        values = np.array([pub.data.evs.item() for pub in result])
        return values
    else:
        # V1 API
        job = estimator.run(
            [circuit] * len(parameter_values),
            observables,
            parameter_values=parameter_values
        )
        result = job.result()
        return np.array(result.values)


# -------------------------
# MAIN
# -------------------------
def main():
    # sanity: dataset dirs exist?
    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        raise FileNotFoundError(f"Make sure '{train_dir}' and '{val_dir}' exist and contain subfolders per class.")

    x_train, y_train, x_val, y_val, class_names, num_classes = load_and_preprocess()

    # convert labels to ints (tf may use numpy dtype)
    y_train = np.array(y_train, dtype=int)
    y_val = np.array(y_val, dtype=int)

    # reduce num_classes if necessary (observables generation expects it)
    if num_classes < 1:
        raise RuntimeError("No classes found in dataset.")

    # Train
    theta, circuit, x_params, weight_params, observables = train_qcnn(
        x_train, y_train, x_val, y_val, class_names, n_qubits=N_COMPONENTS, num_classes=num_classes + 1,
        n_blocks=2, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR
    )
    print("Training complete.")


if __name__ == "__main__":
    main()

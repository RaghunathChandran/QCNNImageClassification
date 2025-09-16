import tensorflow as tf
import numpy as np
from qiskit_aer import Aer
from sklearn.decomposition import PCA
from qiskit_algorithms.optimizers import COBYLA
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit_machine_learning.algorithms.classifiers import VQC
from qiskit.primitives import Sampler
from sklearn.preprocessing import StandardScaler

from qiskit.aqua import QuantumInstance
from qiskit.aqua.algorithms import VQC
import time

#from qiskit.utils import QuantumInstance

# Define image and batch parameters
IMG_WIDTH = 4
IMG_HEIGHT = 4
BATCH_SIZE = 32

# Specify the root directory of your dataset
train_dir = 'devdata/train'
val_dir = 'devdata/validation'

# Load the training dataset using TensorFlow
train_dataset = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    labels='inferred',
    label_mode='int',
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE
)

val_dataset = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    labels='inferred',
    label_mode='int',
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE
)

class_names = train_dataset.class_names
num_classes = len(class_names)
print("Class names:", class_names)

# Function to extract data from the tf.data.Dataset
def extract_dataset(dataset):
    images = []
    labels = []
    for image_batch, label_batch in dataset:
        images.append(image_batch.numpy())
        labels.append(label_batch.numpy())
    images = np.concatenate(images, axis=0)
    labels = np.concatenate(labels, axis=0)
    return images, labels



def qcnn_model_train():

    # Extract NumPy arrays from the datasets
    x_train, y_train = extract_dataset(train_dataset)
    x_val, y_val = extract_dataset(val_dataset)

    # Further preprocess for Qiskit: rescale and flatten
    x_train = x_train.reshape(x_train.shape[0], -1) / 255.0
    x_val = x_val.reshape(x_val.shape[0], -1) / 255.0



    # Assuming x_train is already flattened to 48 features per sample
    #x_train_48 = np.random.rand(100, int(x_train.shape[1]))
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)

    # Apply PCA to reduce the features to 16
    n_components = 16
    pca = PCA(n_components=n_components)
    x_train_pca = pca.fit_transform(x_train_scaled)
    x_val_pca = pca.transform(x_val_scaled)

    # Now, set the number of qubits based on the reduced data
    num_qubits = int(x_train_pca.shape[1])

    print(f"Reduced x_train shape: {x_train_pca.shape}")
    print(f"Number of qubits: {num_qubits}")

    # Define the feature map for encoding classical data
    #num_qubits = 28#int(x_train.shape[1])
    print("Number of qubits (features):", num_qubits)
    feature_map = ZZFeatureMap(feature_dimension=num_qubits, reps=2, entanglement='linear')

    # Define the ansatz (variational form) for the learning
    ansatz = RealAmplitudes(num_qubits, reps=3)

    # Use COBYLA optimizer, a standard choice for variational circuits
    optimizer = COBYLA(maxiter=100)

    # initilizing backend
    backend = Aer.get_backend('qasm_simulator')
    backend_options = {"method": "statevector"}

    # creating a quantum instance
    quantum_instance = QuantumInstance(backend, shots=1024, seed_simulator=seed, seed_transpiler=seed, backend_options=backend_options)

    #initilizing VQC object
    vqc = VQC(optimizer=cobyla, feature_map=feature_map, var_form=var, callback=call_back_vqc, training_dataset=training_input, 
            test_dataset=test_input, datapoints=datapoints[0])
    try:
        vqc = VQC(
            num_qubits=num_qubits,
            feature_map=feature_map,
            ansatz=ansatz,
            optimizer=optimizer,
            backend=backend    
            #sampler=sampler
        )
        print("VQC instance created successfully!")
    except Exception as e:
        print("Error creating VQC instance:", e)
        return
    # Alternatively, using VQC directly
    #vqc = VQC(feature_map, ansatz, optimizer, backend)

    # Train the QCNN model with Qiskit
    print("Training QCNN model...")
    vqc.fit(x_train_pca, y_train)

    # Evaluate the model
    score_train = vqc.score(x_train, y_train)
    score_val = vqc.score(x_val, y_val)

    print(f"Training accuracy: {score_train * 100:.2f}%")
    print(f"Validation accuracy: {score_val * 100:.2f}%")

if __name__ == "__main__":

    qcnn_model_train()  
       
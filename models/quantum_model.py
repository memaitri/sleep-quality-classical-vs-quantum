"""
Quantum module: Variational Quantum Classifier (VQC) on the top 3 features
by classical feature importance (steps, screen_time, bedtime_variance).
3 qubits, angle encoding via ZZFeatureMap, RealAmplitudes ansatz, COBYLA
optimizer, run on Qiskit's Aer statevector simulator (no real QPU needed).

Reproducibility is ensured by:
  - np.random.seed(42)
  - qiskit_algorithms.utils.algorithm_globals.random_seed = 42
  - a fixed all-zeros initial_point passed to VQC (no random starting weights)
"""
import time
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# ── Reproducibility seeds ────────────────────────────────────────────────────
np.random.seed(42)
from qiskit_algorithms.utils import algorithm_globals
algorithm_globals.random_seed = 42
# ─────────────────────────────────────────────────────────────────────────────

from qiskit.circuit.library import zz_feature_map, real_amplitudes
from qiskit_machine_learning.algorithms.classifiers import VQC
from qiskit_algorithms.optimizers import COBYLA

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

TOP_FEATURES = ["steps", "screen_time", "bedtime_variance"]

X_train = pd.read_csv(MODELS_DIR / "X_train.csv")[TOP_FEATURES]
X_test  = pd.read_csv(MODELS_DIR / "X_test.csv")[TOP_FEATURES]
y_train = pd.read_csv(MODELS_DIR / "y_train.csv").iloc[:, 0].values
y_test  = pd.read_csv(MODELS_DIR / "y_test.csv").iloc[:, 0].values

# Angle encoding needs bounded inputs -> scale to [0, pi]
scaler = MinMaxScaler(feature_range=(0, np.pi))
X_train_q = scaler.fit_transform(X_train)
X_test_q  = scaler.transform(X_test)

num_qubits  = len(TOP_FEATURES)
feature_map = zz_feature_map(feature_dimension=num_qubits, reps=2, entanglement="linear")
ansatz      = real_amplitudes(num_qubits=num_qubits, reps=2)

# Fixed initial_point: all zeros, deterministic across every run
initial_point = np.zeros(ansatz.num_parameters)

optimizer = COBYLA(maxiter=100)

vqc = VQC(
    feature_map=feature_map,
    ansatz=ansatz,
    optimizer=optimizer,
    initial_point=initial_point,
)

print("Training VQC (this takes a few minutes)...")
start = time.time()
vqc.fit(X_train_q, y_train)
train_time = time.time() - start

preds = vqc.predict(X_test_q)

metrics = {
    "accuracy":       float(accuracy_score(y_test, preds)),
    "f1":             float(f1_score(y_test, preds)),
    "precision":      float(precision_score(y_test, preds)),
    "recall":         float(recall_score(y_test, preds)),
    "train_time_sec": round(train_time, 4),
    "num_qubits":     num_qubits,
    "features_used":  TOP_FEATURES,
}

print("Quantum (VQC) results:")
for k, v in metrics.items():
    print(f"  {k}: {v}")

# Save weights + scaler for the app
np.save(MODELS_DIR / "quantum_weights.npy", vqc.weights)
joblib.dump(scaler, MODELS_DIR / "quantum_scaler.joblib")

with open(MODELS_DIR / "quantum_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nSaved quantum artifacts to", MODELS_DIR)

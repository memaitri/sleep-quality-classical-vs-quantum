# Sleep Quality Predictor — Classical AI vs Quantum VQC

IEEE Quantum AI Hackathon 2026 submission.

## Problem
Predict whether a day's habits (steps, resting heart rate, screen time, bedtime
consistency) lead to good or poor sleep quality, and compare a classical
model against a quantum model on the same task.

## Structure
```
sleepq/
├── data/
│   ├── generate_dataset.py   # simulated wearable dataset (600 samples)
│   └── sleep_data.csv
├── models/
│   ├── classical_model.py    # Random Forest baseline
│   ├── quantum_model.py      # VQC (3 qubits, ZZFeatureMap + RealAmplitudes)
│   ├── classical_metrics.json
│   ├── quantum_metrics.json
│   └── (saved model artifacts)
└── app/
    └── app.py                
```

## Run it
```
pip install pandas numpy scikit-learn joblib qiskit qiskit-machine-learning qiskit-algorithms streamlit

python data/generate_dataset.py
python models/classical_model.py
python models/quantum_model.py
streamlit run app/app.py
```

## Results (test set, 150 samples)
| Metric      | Classical (RF) | Quantum (VQC) |
|-------------|----------------|---------------|
| Accuracy    | 80.00%         | 58.00%        |
| F1          | 79.45%         | 55.94%        |
| Precision   | 81.69%         | 58.82%        |
| Recall      | 77.33%         | 53.33%        |
| Train time  | 0.43s          | 124.56s       |

## Honest takeaway
On this tabular, low-dimensional dataset, the classical Random Forest
clearly outperforms the quantum VQC on both accuracy and speed. This is
expected and reported honestly rather than inflated — quantum kernel
methods tend to show advantage on data with genuinely high-dimensional or
complex entangled feature structure, which a 3-4 feature wearable dataset
does not have. The value of the quantum module here is a correctly built,
simulator-run VQC pipeline demonstrating the ZZFeatureMap → entangling
ansatz → variational training loop, benchmarked fairly against the same
train/test split as the classical model.

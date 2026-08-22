"""
Classical baseline: Random Forest classifier on all 4 features.
Also fits a StandardScaler saved for reuse by the quantum model (same split,
same preprocessing, fair comparison).
"""
import time
import json
import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_DIR / "sleep_data.csv")
X = df[["steps", "heart_rate", "screen_time", "bedtime_variance"]]
y = df["sleep_quality"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

start = time.time()
clf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
clf.fit(X_train_s, y_train)
train_time = time.time() - start

preds = clf.predict(X_test_s)

metrics = {
    "accuracy": accuracy_score(y_test, preds),
    "f1": f1_score(y_test, preds),
    "precision": precision_score(y_test, preds),
    "recall": recall_score(y_test, preds),
    "train_time_sec": round(train_time, 4),
}

print("Classical (Random Forest) results:")
for k, v in metrics.items():
    print(f"  {k}: {v}")

print("\nFeature importances:")
for feat, imp in zip(X.columns, clf.feature_importances_):
    print(f"  {feat}: {imp:.3f}")

# Save everything needed downstream
joblib.dump(clf, MODELS_DIR / "classical_rf.joblib")
joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
X_train.to_csv(MODELS_DIR / "X_train.csv", index=False)
X_test.to_csv(MODELS_DIR / "X_test.csv", index=False)
y_train.to_csv(MODELS_DIR / "y_train.csv", index=False)
y_test.to_csv(MODELS_DIR / "y_test.csv", index=False)

with open(MODELS_DIR / "classical_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nSaved model artifacts to", MODELS_DIR)

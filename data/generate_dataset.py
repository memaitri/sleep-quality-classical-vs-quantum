"""
Generates a simulated wearable-style dataset for sleep-quality prediction.
Features: steps, avg_heart_rate, screen_time_hrs, bedtime_variance_min
Target: sleep_quality (1 = good, 0 = poor)

Simulated because no single public dataset combines steps + HR + screen time +
sleep quality cleanly. Rule-based label generation keeps the signal realistic
and controllable, and lets both the classical and quantum models be evaluated
on ground truth we understand.
"""
import numpy as np
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(42)
N = 600

steps = np.random.normal(7000, 2500, N).clip(500, 20000)
heart_rate = np.random.normal(70, 8, N).clip(45, 110)
screen_time = np.random.normal(5, 2, N).clip(0.5, 14)
bedtime_variance = np.random.normal(45, 30, N).clip(0, 180)  # minutes of bedtime inconsistency

# Rule-based quality score (higher = better sleep quality)
score = (
    0.00025 * steps
    - 0.02 * heart_rate
    - 0.18 * screen_time
    - 0.015 * bedtime_variance
    + np.random.normal(0, 0.6, N)  # noise
)

threshold = np.median(score)
sleep_quality = (score > threshold).astype(int)

df = pd.DataFrame({
    "steps": steps.round(0),
    "heart_rate": heart_rate.round(1),
    "screen_time": screen_time.round(2),
    "bedtime_variance": bedtime_variance.round(1),
    "sleep_quality": sleep_quality
})

df.to_csv(DATA_DIR / "sleep_data.csv", index=False)
print(df.head())
print("\nClass balance:\n", df["sleep_quality"].value_counts())

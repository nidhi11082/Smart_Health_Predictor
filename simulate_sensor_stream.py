# simulate_sensor_stream.py
# 🎯 Simulate real-time health sensor streaming to Django backend

import os
import json
import time
import pandas as pd
import requests
import random

BASE = os.path.dirname(os.path.abspath(__file__))
API_URL = "http://127.0.0.1:8000/api/predict/"
CSV_PATH = os.path.join(BASE, 'data', 'test.csv')

# ---------------- LOAD DATA ----------------
df = pd.read_csv(CSV_PATH)
print(f"✅ Loaded {len(df)} samples from {CSV_PATH}")

# Drop the label column if present
X = df.drop(columns=['Activity'], errors='ignore')

# ✅ Shuffle data initially to avoid repeating one label
X = X.sample(frac=1, random_state=42).reset_index(drop=True)
print(f"🧠 Streaming {len(X)} samples with {X.shape[1]} features each")

# ---------------- SIMULATE STREAM ----------------
for i in range(0, len(X)):
    # Randomize slight noise to mimic real sensor variance
    sample = X.iloc[i].copy()
    noise = [val + random.uniform(-0.01, 0.01) for val in sample]
    payload = {"features": noise}

    try:
        res = requests.post(
            API_URL,
            data=json.dumps(payload),
            headers={"Content-Type": "application/json"},
            timeout=5
        )
        print(f"[{i+1}] HTTP {res.status_code} -> {res.text}")
    except Exception as e:
        print("❌ Connection Error:", e)
        break

    time.sleep(1)  # 1 second interval

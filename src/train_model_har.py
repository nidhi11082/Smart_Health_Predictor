# src/train_model_har.py
# 🚀 Train a smart, balanced Human Activity Recognition model

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
import joblib

# ---------------- CONFIG ----------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'train.csv')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

os.makedirs(MODELS_DIR, exist_ok=True)

# ---------------- LOAD & PREPROCESS DATA ----------------
print(f"📥 Loading dataset from: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)

if 'Activity' not in df.columns:
    raise SystemExit("❌ ERROR: 'Activity' column not found in train.csv")

# ✅ Balance classes
print("⚖️ Balancing dataset by class size...")
min_size = df['Activity'].value_counts().min()
df_balanced = (
    df.groupby('Activity', group_keys=False)
      .apply(lambda x: x.sample(min_size, random_state=42))
      .reset_index(drop=True)
)

# ✅ Shuffle dataset for randomness
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

X = df_balanced.drop(columns=['Activity'])
y = df_balanced['Activity']

print("\n🔹 Activity distribution (after balancing):")
print(y.value_counts())

# ---------------- ENCODE LABELS ----------------
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print("\n✅ Encoded labels mapping:")
for i, cls in enumerate(le.classes_):
    print(f"   {i} → {cls}")

# ---------------- TRAIN / TEST SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# ---------------- SCALE FEATURES ----------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------- TRAIN MODEL ----------------
print("\n🚀 Training model with XGBoost...")
model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train_scaled, y_train)

# ---------------- EVALUATE ----------------
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print("\n📊 Model Performance:")
print(f"✅ Accuracy: {accuracy:.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))

# ---------------- SAVE MODEL, SCALER, ENCODER ----------------
joblib.dump(model, os.path.join(MODELS_DIR, 'har_emergency_model.joblib'))
joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler.joblib'))
joblib.dump(le, os.path.join(MODELS_DIR, 'label_encoder.joblib'))

print("\n💾 Saved successfully:")
print(f"   🧠 Model   → {os.path.join(MODELS_DIR, 'har_emergency_model.joblib')}")
print(f"   ⚙️ Scaler  → {os.path.join(MODELS_DIR, 'scaler.joblib')}")
print(f"   🏷️ Encoder → {os.path.join(MODELS_DIR, 'label_encoder.joblib')}")
print("\n🎉 Training completed successfully!")


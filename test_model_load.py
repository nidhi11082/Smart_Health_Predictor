import joblib
import os
import numpy as np

base = r"C:\Users\Suhani Sahu\OneDrive\Desktop\Smart_Health_Predictor"

model = joblib.load(os.path.join(base, "models", "har_emergency_model.joblib"))
scaler = joblib.load(os.path.join(base, "models", "scaler.joblib"))

print("✅ Model and scaler loaded successfully!")
print("Number of input features expected:", model.n_features_in_)

# make a dummy sample with correct number of features
sample = np.zeros((1, model.n_features_in_))
scaled = scaler.transform(sample)
pred = model.predict(scaled)

print("Prediction for zero sample →", pred)

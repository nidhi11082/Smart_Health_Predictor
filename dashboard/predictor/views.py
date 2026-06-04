import os
import joblib
import numpy as np
import datetime
import json
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from .models import PredictionLog  # ✅ Import your DB model

# ----------------- LOAD MODEL, SCALER, ENCODER -----------------
base_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(base_dir, "../../"))

model_path = os.path.join(project_root, 'models', 'har_emergency_model.joblib')
scaler_path = os.path.join(project_root, 'models', 'scaler.joblib')
encoder_path = os.path.join(project_root, 'models', 'label_encoder.joblib')

try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    encoder = joblib.load(encoder_path)
    print("✅ Model, Scaler, and Encoder loaded successfully!")
except Exception as e:
    print("❌ Error loading model/scaler/encoder:", e)

# ----------------- GLOBAL VARIABLES -----------------
latest_prediction = None
history = []  # used for live display in dashboard


# ----------------- HOME PAGE VIEW -----------------
def home(request):
    """Render main dashboard page"""
    global latest_prediction, history
    return render(request, 'index.html', {
        'prediction': latest_prediction,
        'history': history
    })


# ----------------- API ENDPOINT FOR PREDICTIONS -----------------
@csrf_exempt
def predict_api(request):
    """Handle incoming sensor data (POST) and return prediction"""
    global latest_prediction, history

    if request.method == "POST":
        try:
            # Parse incoming JSON
            data = json.loads(request.body)
            features = np.array(data["features"]).reshape(1, -1)

            # Scale and predict
            scaled = scaler.transform(features)
            pred_encoded = model.predict(scaled)[0]
            pred = encoder.inverse_transform([int(pred_encoded)])[0]

            # Determine if it’s an emergency
            emergency = pred.upper() in ["FALL", "LAYING"]

            # Store to DB (SQLite)
            PredictionLog.objects.create(prediction=pred, emergency=emergency)

            # Update history for frontend
            timestamp = datetime.datetime.now().strftime("%H:%M:%S")
            history.append({
                "timestamp": timestamp,
                "prediction": pred,
                "emergency": emergency
            })
            if len(history) > 20:
                history.pop(0)

            latest_prediction = pred

            # Respond to simulator
            return JsonResponse({
                "prediction": pred,
                "emergency": emergency
            })

        except Exception as e:
            return JsonResponse({"error": str(e)}, status=400)

    elif request.method == "GET":
        # Return recent history for dashboard
        return JsonResponse({
            "history": history,
            "prediction": latest_prediction
        })

    return JsonResponse({"message": "Send POST JSON with 'features' key."})

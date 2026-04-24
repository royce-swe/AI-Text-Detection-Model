"""
Flask web server for the AI Text Detection app.
Loads the pre-trained model and exposes a prediction API.
"""

from flask import Flask, request, jsonify, send_from_directory
import joblib
import numpy as np
import os

app = Flask(__name__, static_folder="static")

# -----------------------
# Load model at startup
# -----------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "ai_detector_model.pkl")

print("Loading AI detection model...")
model = joblib.load(MODEL_PATH)
print("Model loaded successfully!")


@app.route("/")
def index():
    """Serve the main page."""
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Predict whether the submitted text is AI-generated or human-written.

    Expects JSON: { "text": "..." }
    Returns JSON: { "prediction": "AI" | "Human", "confidence": 0.0-1.0 }
    """
    data = request.get_json(silent=True)

    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field in request body."}), 400

    text = data["text"].strip()

    if len(text) < 50:
        return jsonify({"error": "Please provide at least 50 characters for a reliable analysis."}), 400

    if len(text) > 50000:
        return jsonify({"error": "Text is too long. Please limit to 50,000 characters."}), 400

    try:
        # Get prediction
        prediction = model.predict([text])[0]

        # Get decision function score for confidence
        decision_score = model.decision_function([text])[0]

        # Convert decision function to a 0-1 confidence using sigmoid
        confidence = 1 / (1 + np.exp(-abs(decision_score)))

        label = "AI" if prediction == 1 else "Human"

        return jsonify({
            "prediction": label,
            "confidence": round(float(confidence), 4)
        })

    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)

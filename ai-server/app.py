from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)
CORS(app)

# ================= LOAD MODEL =================
model = load_model("isl_model.h5")

# ⚠️ MUST MATCH TRAINING
GESTURES = ["I LOVE YOU", "HELLO", "YES", "NO", "THANKYOU"]
SEQUENCE_LENGTH = 30
FEATURES = 126   # TWO HANDS

@app.route("/", methods=["GET"])
def home():
    return "ISL AI Server Running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    sequence = data.get("sequence")

    # Validate input
    if sequence is None:
        return jsonify({"error": "No sequence provided"}), 400

    sequence = np.array(sequence)

    if sequence.shape != (SEQUENCE_LENGTH, FEATURES):
        return jsonify({
            "error": "Invalid sequence shape",
            "expected": [SEQUENCE_LENGTH, FEATURES],
            "received": list(sequence.shape)
        }), 400

    # Predict
    input_data = np.expand_dims(sequence, axis=0)
    prediction = model.predict(input_data, verbose=0)[0]

    gesture = GESTURES[int(np.argmax(prediction))]
    confidence = float(np.max(prediction))

    return jsonify({
        "gesture": gesture,
        "confidence": confidence
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

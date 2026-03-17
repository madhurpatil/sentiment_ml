from flask import Flask, render_template, request
from utils.predictor import predict
from utils.decision import decide
from utils.uncertainity import compute_uncertainty

app = Flask(__name__)

# -------------------------------
# HOME PAGE
# -------------------------------
@app.route("/")
def home():
    return render_template("index.html")

# -------------------------------
# ANALYZE ROUTE
# -------------------------------
@app.route("/analyze", methods=["POST"])
def analyze():

    # 🔹 Get text input
    text = request.form.get("text", "")

    # 🔹 Safe metadata extraction (NO crash now)
    sleep = int(request.form.get("sleep", 5))
    stress = int(request.form.get("stress", 3))
    energy = int(request.form.get("energy", 3))
    time = request.form.get("time", "morning")

    # 🔹 Model prediction
    emotion, intensity, confidence = predict(text, sleep, energy, stress)

    # 🔹 Decision logic
    action, timing = decide(emotion, intensity, stress, energy, time)

    # 🔹 Uncertainty
    uncertain = compute_uncertainty(confidence, intensity)

    # 🔹 Render result
    return render_template(
        "result.html",
        text=text,
        emotion=emotion,
        intensity=intensity,
        confidence=confidence,
        action=action,
        timing=timing,
        uncertain=uncertain
    )

# -------------------------------
# RUN SERVER
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)
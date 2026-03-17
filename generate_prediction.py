import pandas as pd
from utils.predictor import predict
from utils.decision import decide
from utils.uncertainity import compute_uncertainty

# Load test data
df = pd.read_csv("data/test.csv")

results = []

for _, row in df.iterrows():

    text = str(row["journal_text"])

    # ✅ Extract metadata properly
    sleep = int(row.get("sleep_hours", 5))
    energy = int(row.get("energy_level", 3))
    stress = int(row.get("stress_level", 3))
    time = row.get("time_of_day", "morning")

    # ✅ FIXED CALL
    emotion, intensity, confidence = predict(text, sleep, energy, stress)

    # Decision
    action, timing = decide(emotion, intensity, stress, energy, time)

    # Uncertainty
    uncertain = compute_uncertainty(confidence, intensity)

    results.append({
        "id": row["id"],
        "predicted_state": emotion,
        "predicted_intensity": intensity,
        "confidence": confidence,
        "uncertain_flag": uncertain,
        "what_to_do": action,
        "when_to_do": timing
    })

# Save output
pd.DataFrame(results).to_csv("predictions.csv", index=False)

print("✅ predictions.csv generated successfully!")
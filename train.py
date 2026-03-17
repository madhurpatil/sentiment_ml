import pandas as pd
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

print("Loading dataset...")

df = pd.read_csv("data/train.csv", engine="python", on_bad_lines="skip")

# Clean
df = df.dropna()

print("Columns:", df.columns)

# Correct column names (VERY IMPORTANT)
TEXT_COL = "journal_text"
EMOTION_COL = "emotional_state"
INTENSITY_COL = "intensity"

# Features
X_text = df[TEXT_COL].astype(str)

# Add metadata features
meta_features = df[[
    "sleep_hours",
    "energy_level",
    "stress_level"
]]

# Combine text + metadata
vectorizer = TfidfVectorizer(max_features=3000)
X_text_vec = vectorizer.fit_transform(X_text)

import numpy as np
X = np.hstack((X_text_vec.toarray(), meta_features.values))

# Targets
y_emotion = df[EMOTION_COL]
y_intensity = df[INTENSITY_COL]

# Train models
emotion_model = LogisticRegression(max_iter=200)
emotion_model.fit(X, y_emotion)

intensity_model = LogisticRegression(max_iter=200)
intensity_model.fit(X, y_intensity)

# Save
os.makedirs("model", exist_ok=True)

pickle.dump(vectorizer, open("model/vectorizer.pkl", "wb"))
pickle.dump(emotion_model, open("model/emotion.pkl", "wb"))
pickle.dump(intensity_model, open("model/intensity.pkl", "wb"))

print("✅ Training complete")
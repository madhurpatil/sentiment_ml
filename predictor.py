import pickle
import numpy as np

vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))
emotion_model = pickle.load(open("model/emotion.pkl", "rb"))
intensity_model = pickle.load(open("model/intensity.pkl", "rb"))

def predict(text, sleep, energy, stress):

    text_vec = vectorizer.transform([text]).toarray()

    meta = np.array([[sleep, energy, stress]])

    X = np.hstack((text_vec, meta))

    emotion = emotion_model.predict(X)[0]
    intensity = int(intensity_model.predict(X)[0])

    confidence = max(emotion_model.predict_proba(X)[0])

    return emotion, intensity, round(confidence, 2)
"""Sentiment ensemble used by the API: TF-IDF + Logistic Regression and a tuned BiGRU.
The two probabilities are averaged and compared with a threshold chosen on validation."""
import json
from pathlib import Path

import joblib
import numpy as np
from tensorflow import keras

from config import MAX_LEN
from preprocessing import clean_text, encode_texts

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


class SentimentEnsemble:
    def __init__(self, artifacts_dir=ARTIFACTS):
        d = Path(artifacts_dir)
        bundle = joblib.load(d / "baseline_tfidf_logreg.joblib")
        self.tfidf, self.logreg = bundle["tfidf"], bundle["model"]
        self.bigru = keras.models.load_model(d / "tuned_model.keras", compile=False)
        with open(d / "vocab.json") as f:
            self.word_index = json.load(f)
        with open(d / "thresholds.json") as f:
            self.thresholds = json.load(f)

    def predict_proba(self, texts):
        """Return three arrays: baseline, BiGRU and ensemble probability of POSITIVE."""
        cleaned = [clean_text(t) for t in texts]
        p_base = self.logreg.predict_proba(self.tfidf.transform(cleaned))[:, 1]
        X = encode_texts(cleaned, self.word_index, MAX_LEN)
        p_gru = self.bigru.predict(X, batch_size=256, verbose=0).ravel()
        return p_base, p_gru, (p_base + p_gru) / 2

    def predict(self, texts):
        """Return one dict per review: the label and the three probabilities."""
        p_base, p_gru, p_ens = self.predict_proba(texts)
        t = self.thresholds["ensemble"]
        return [{"sentiment": "Positive" if p >= t else "Negative",
                 "p_ensemble": float(p),
                 "p_baseline": float(a),
                 "p_bigru": float(b)}
                for a, b, p in zip(p_base, p_gru, p_ens)]
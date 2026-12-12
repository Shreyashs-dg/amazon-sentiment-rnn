"""Sentiment ensemble used by the API: TF-IDF + Logistic Regression and a tuned BiGRU.
The two probabilities are averaged and compared with a threshold chosen on validation."""
import json
import math
from pathlib import Path

import joblib
from tensorflow import keras

from config import MAX_LEN
from preprocessing import clean_text, encode_texts

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
MAX_CHARS = 20000     # longer reviews are cut first (the BiGRU only reads 200 words anyway)


def to_score(p, threshold):
    """Display score: shifts the log-odds so the decision threshold becomes exactly 0.5.
    A score of 0.5 or more always means Positive. It is a ranking score, not a true probability."""
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    t = min(max(float(threshold), 1e-6), 1 - 1e-6)
    z = math.log(p / (1 - p)) - math.log(t / (1 - t))
    return 1 / (1 + math.exp(-z))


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

    def _probabilities(self, cleaned):
        """Baseline, BiGRU and ensemble probability of POSITIVE for already-cleaned texts."""
        p_base = self.logreg.predict_proba(self.tfidf.transform(cleaned))[:, 1]
        X = encode_texts(cleaned, self.word_index, MAX_LEN)
        p_gru = self.bigru.predict(X, batch_size=256, verbose=0).ravel()
        return p_base, p_gru, (p_base + p_gru) / 2

    def predict_proba(self, texts):
        """For a list of normal text strings (used by the consistency check)."""
        return self._probabilities([clean_text(t) for t in texts])

    def predict_batch(self, texts, chunk_size=1000):
        """One result per input. Empty, missing or non-text items get sentiment None."""
        texts = list(texts)
        results = [{"sentiment": None, "score": None, "p_ensemble": None,
                    "p_baseline": None, "p_bigru": None} for _ in texts]

        valid_idx, cleaned = [], []
        for i, value in enumerate(texts):
            if isinstance(value, str):
                c = clean_text(value[:MAX_CHARS])
                if c:                              # skip texts that are empty after cleaning
                    valid_idx.append(i)
                    cleaned.append(c)

        t = self.thresholds["ensemble"]
        for start in range(0, len(cleaned), chunk_size):
            part = cleaned[start:start + chunk_size]
            p_base, p_gru, p_ens = self._probabilities(part)
            for j, (a, b, p) in enumerate(zip(p_base, p_gru, p_ens)):
                results[valid_idx[start + j]] = {
                    "sentiment": "Positive" if p >= t else "Negative",
                    "score": round(to_score(p, t), 4),
                    "p_ensemble": float(p), "p_baseline": float(a), "p_bigru": float(b)}
        return results

    def predict(self, texts):
        return self.predict_batch(texts)
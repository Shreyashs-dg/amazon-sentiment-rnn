"""Check that src/predict.py reproduces the probabilities saved in Module 9 (test set)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))
from predict import SentimentEnsemble

N = 200
test = pd.read_csv(ROOT / "data/processed/test.csv")
saved = pd.read_csv(ROOT / "data/processed/test_probabilities.csv")
assert len(test) == len(saved)

rng = np.random.default_rng(42)
idx = rng.choice(len(test), size=N, replace=False)
ids = test.loc[idx, "Id"].to_numpy()

raw = pd.read_csv(ROOT / "data/raw/Reviews.csv", usecols=["Id", "Text"]).set_index("Id")
texts = raw.loc[ids, "Text"].tolist()            # RAW review text, with HTML etc.

model = SentimentEnsemble()
p_base, p_gru, p_ens = model.predict_proba(texts)

checks = {"TF-IDF + LogReg": p_base, "Tuned BiGRU": p_gru, "Ensemble": p_ens}
worst = 0.0
for name, new in checks.items():
    old = saved.loc[idx, name].to_numpy()
    diff = float(np.abs(new - old).max())
    worst = max(worst, diff)
    print(f"{name:16s} max difference: {diff:.6f}")

t = model.thresholds["ensemble"]
same = float(((p_ens >= t) == (saved.loc[idx, "Ensemble"].to_numpy() >= t)).mean())
print("same ensemble label as Module 9:", same)

assert worst < 1e-3 and same == 1.0, "MISMATCH between the app code and the notebook results"
print("PASSED: the app code matches the notebook results")
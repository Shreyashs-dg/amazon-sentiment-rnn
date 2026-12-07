import json, sys
import numpy as np, pandas as pd

sys.path.append("src")
from config import MAX_LEN
from preprocessing import encode_texts

with open("models/vocab.json") as f:
    word_index = json.load(f)

df = pd.read_csv("data/processed/train_full.csv")
X = encode_texts(df["clean_text"], word_index, MAX_LEN)
y = df["label"].to_numpy()

np.savez_compressed("data/processed/sequences_full.npz", X_train_full=X, y_train_full=y)
print(X.shape, y.shape, np.bincount(y))
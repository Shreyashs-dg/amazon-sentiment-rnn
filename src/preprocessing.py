import re
from collections import Counter
import numpy as np

PAD_ID = 0
OOV_ID = 1


def clean_text(text: str) -> str:
    """Same cleaning as in notebook 02, for a single string."""
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)             # HTML tags
    text = re.sub(r"&[a-z]+;|&#\d+;", " ", text)     # HTML entities
    text = re.sub(r"http\S+|www\.\S+", " ", text)    # links
    text = re.sub(r"[^a-z0-9' ]", " ", text)         # keep letters, digits, apostrophes
    text = re.sub(r"\s+", " ", text).strip()         # tidy spaces
    return text


def build_vocab(texts, vocab_size):
    """Return {word: id} for the most common words. ids start at 2."""
    counter = Counter()
    for t in texts:
        counter.update(t.split())
    most_common = counter.most_common(vocab_size - 2)    # 2 ids are reserved
    return {word: i + 2 for i, (word, _) in enumerate(most_common)}


def encode_texts(texts, word_index, max_len):
    """Turn texts into a (n_texts, max_len) array of ids. Pads and cuts at the end."""
    texts = list(texts)
    X = np.zeros((len(texts), max_len), dtype="int32")    # 0 = padding
    for i, text in enumerate(texts):
        ids = [word_index.get(w, OOV_ID) for w in text.split()[:max_len]]
        X[i, :len(ids)] = ids
    return X
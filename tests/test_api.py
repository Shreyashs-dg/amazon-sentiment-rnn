import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "app" / "static" / "sample_reviews.csv"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:          # the "with" runs the startup, so the models load once
        yield c


def upload(client, content, name="reviews.csv", data=None, params=None):
    raw = content.encode("utf-8") if isinstance(content, str) else content
    return client.post("/predict/batch", files={"file": (name, raw, "text/csv")}, data=data, params=params)


# ---------- basic pages ----------
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "models_loaded": True}


def test_home_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Amazon Review Sentiment" in r.text


# ---------- single review ----------
def test_predict_positive(client):
    r = client.post("/predict", json={"text": "Great coffee, rich flavor. Will definitely buy again!"})
    assert r.status_code == 200
    body = r.json()
    assert body["sentiment"] == "Positive" and body["score"] > 0.5


def test_predict_negative(client):
    r = client.post("/predict", json={"text": "Terrible taste, total waste of money."})
    assert r.status_code == 200
    body = r.json()
    assert body["sentiment"] == "Negative" and body["score"] < 0.5


@pytest.mark.parametrize("text", ["", "!!!", "   ", "<br />", "x" * 5001])
def test_predict_rejects_bad_text(client, text):
    assert client.post("/predict", json={"text": text}).status_code == 422


# ---------- file upload ----------
def test_batch_json_summary(client):
    r = upload(client, SAMPLE.read_bytes(), "sample_reviews.csv")
    body = r.json()
    assert r.status_code == 200
    assert body["text_column"] == "Text"
    assert (body["rows"], body["positive"], body["negative"], body["skipped"]) == (4, 1, 2, 1)
    assert len(body["preview"]) == 4


def test_batch_csv_download(client):
    r = upload(client, SAMPLE.read_bytes(), "sample_reviews.csv", params={"response_format": "csv"})
    assert r.status_code == 200
    assert "sample_reviews_with_sentiment.csv" in r.headers["content-disposition"]
    out = pd.read_csv(io.BytesIO(r.content), encoding="utf-8-sig")
    assert list(out.columns) == ["Id", "Summary", "Text", "sentiment", "sentiment_score"]
    assert len(out) == 4
    assert out.loc[0, "sentiment"] == "Positive"
    assert pd.isna(out.loc[2, "sentiment"])           # the empty review stays blank


def test_batch_avoids_column_name_clash(client):
    r = upload(client, "Text,sentiment\nGreat coffee!,old\n", params={"response_format": "csv"})
    out = pd.read_csv(io.BytesIO(r.content), encoding="utf-8-sig")
    assert list(out.columns) == ["Text", "sentiment", "sentiment_new", "sentiment_new_score"]
    assert out.loc[0, "sentiment"] == "old"            # the user's own column is untouched


def test_batch_latin1_file(client):
    r = upload(client, "Text\ncafé is great, loved it\n".encode("latin-1"))
    assert r.status_code == 200 and r.json()["rows"] == 1


def test_batch_uses_requested_column(client):
    csv_text = "a,b\nGreat coffee, will buy again!,Terrible taste, total waste of money.\n"
    csv_text = 'a,b\n"Great coffee, will buy again!","Terrible taste, total waste of money."\n'
    r = upload(client, csv_text, data={"text_column": "b"})
    assert r.status_code == 200
    assert r.json()["text_column"] == "b" and r.json()["negative"] == 1


# ---------- upload errors ----------
def test_batch_rejects_non_csv(client):
    assert upload(client, "hello", name="notes.txt").status_code == 400


def test_batch_unknown_column(client):
    r = upload(client, "Text\nhello world\n", data={"text_column": "nope"})
    assert r.status_code == 400 and "not found" in r.json()["detail"]


def test_batch_no_text_column(client):
    assert upload(client, "a,b\n1,2\n3,4\n").status_code == 400


def test_batch_too_many_rows(client):
    assert upload(client, "Text\n" + "ok\n" * 10_001).status_code == 413


def test_batch_empty_file(client):
    assert upload(client, "").status_code == 400
    
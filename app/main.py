"""FastAPI app for the Amazon review sentiment ensemble."""
import io
import re
import os

import pandas as pd
from fastapi import File, Form, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))
from predict import SentimentEnsemble  # noqa: E402

state = {}
model_lock = threading.Lock()      # one prediction at a time, so the Keras model is never used in parallel


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = SentimentEnsemble()      # the models are loaded once, when the server starts
    yield
    state.clear()


app = FastAPI(title="Amazon Review Sentiment API", version="1.0.0", lifespan=lifespan)


class ReviewIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, examples=["This coffee is amazing!"])


class ReviewOut(BaseModel):
    sentiment: str
    score: float
    p_baseline: float
    p_bigru: float
    p_ensemble: float


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": "model" in state}


@app.post("/predict", response_model=ReviewOut)
def predict(review: ReviewIn):
    with model_lock:
        result = state["model"].predict_batch([review.text])[0]
    if result["sentiment"] is None:
        raise HTTPException(status_code=422, detail="The review has no readable text.")
    return result

MAX_BYTES = 10 * 1024 * 1024      # 10 MB
MAX_ROWS = int(os.environ.get("MAX_ROWS", "10000"))     # the hosted version sets a smaller number
TEXT_COLUMN_NAMES = ["text", "review", "reviews", "review_text", "reviewtext",
                     "comment", "comments", "content", "body"]


def read_csv_bytes(content: bytes) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "latin-1"):        # latin-1 is the fallback for Excel files
        try:
            return pd.read_csv(io.BytesIO(content), encoding=encoding)
        except UnicodeDecodeError:
            continue
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
            raise HTTPException(status_code=400, detail=f"Could not read the CSV file: {e}")
    raise HTTPException(status_code=400, detail="Could not decode the file. Please save it as UTF-8 CSV.")


def find_text_column(df: pd.DataFrame, requested):
    if requested:
        if requested in df.columns:
            return requested
        raise HTTPException(status_code=400,
                            detail=f"Column '{requested}' not found. Columns in your file: {list(df.columns)}")
    lowered = {str(c).strip().lower(): c for c in df.columns}
    for name in TEXT_COLUMN_NAMES:
        if name in lowered:
            return lowered[name]
    text_like = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype).startswith("str")]
    if text_like:                                    # fallback: the column with the longest text
        return max(text_like, key=lambda c: df[c].astype(str).str.len().mean())
    raise HTTPException(status_code=400,
                        detail=f"Could not find a review column. Columns in your file: {list(df.columns)}")


@app.post("/predict/batch")
async def predict_batch(file: UploadFile = File(...),
                        text_column: str | None = Form(None),
                        response_format: str = Query("json", pattern="^(json|csv)$")):
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file.")
    content = await file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="The file is too large (limit 10 MB).")

    df = read_csv_bytes(content)
    if df.empty:
        raise HTTPException(status_code=400, detail="The file has no rows.")
    if len(df) > MAX_ROWS:
        raise HTTPException(status_code=413,
                            detail=f"Too many rows: the limit is {MAX_ROWS:,} and your file has {len(df):,}.")
    col = find_text_column(df, text_column)

    def score():
        with model_lock:
            return state["model"].predict_batch(df[col].tolist())
    results = await run_in_threadpool(score)         # keeps the server responsive while scoring

    sent_col = "sentiment"
    while sent_col in df.columns:
        sent_col += "_new"
    score_col = f"{sent_col}_score"
    while score_col in df.columns:
        score_col += "_new"
    df[sent_col] = [r["sentiment"] or "" for r in results]
    df[score_col] = [r["score"] for r in results]

    positive = int((df[sent_col] == "Positive").sum())
    negative = int((df[sent_col] == "Negative").sum())
    csv_text = "\ufeff" + df.to_csv(index=False)      # the BOM lets Excel read the file correctly

    if response_format == "csv":
        stem = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(file.filename).stem)
        return Response(content=csv_text.encode("utf-8"), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{stem}_with_sentiment.csv"'})

    head = df.head(10)
    head = head.astype(object).where(head.notna(), "").astype(str).apply(lambda c: c.str.slice(0, 200))
    return {"filename": file.filename, "text_column": col, "rows": len(df),
            "positive": positive, "negative": negative, "skipped": len(df) - positive - negative,
            "preview": head.to_dict(orient="records"), "csv": csv_text}

STATIC_DIR = ROOT / "app" / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC_DIR / "index.html")

@app.get("/limits")
def limits():
    return {"max_rows": MAX_ROWS, "max_mb": MAX_BYTES // (1024 * 1024)}
# Amazon Review Sentiment Analysis

An end-to-end NLP project: classify Amazon Fine Food Reviews as **positive** or **negative**. It compares a TF-IDF baseline against SimpleRNN, LSTM, GRU and a tuned bidirectional GRU, combines the two best models into an ensemble, and serves it through a **FastAPI** app with a web page and a **CSV batch upload**.

![App screenshot](reports/figures/app_screenshot.png)

**Live demo:** not deployed yet. The app runs locally and in Docker (see [Run it](#run-it)).

## Highlights

- **Data:** 568,454 reviews cleaned down to 363,334 unique, labelled reviews. The data is split 80/10/10 **by user**, with zero shared users or texts between train, validation and test.
- **Result:** the ensemble reaches **95.1% accuracy and a macro F1 of 0.904** on 36,980 held-out test reviews. Always predicting "positive" would score 84.9% there, so macro F1 and negative-class metrics are the numbers to watch.
- **Honest finding:** a TF-IDF + Logistic Regression baseline beat every neural model on its own. The tuned BiGRU is 0.010 macro F1 lower (95% bootstrap interval -0.014 to -0.005). The two models make different mistakes, and averaging them gave the best score.
- **No test-set tuning:** decision thresholds were chosen on the validation set only, and the test set was scored once.
- **TensorFlow-free inference:** the BiGRU is re-implemented in NumPy and reproduces the notebook probabilities exactly (difference 0.000000 on 200 test reviews). The Docker image is about 0.7 GB (165 MB compressed) instead of 3.7 GB.
- **Engineering:** 19 automated tests, a notebook-vs-app consistency check, safe handling of empty or messy uploads, and a Dockerfile.

## Problem and data

Dataset: [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) (568,454 reviews, 1 to 5 stars).

- **Labels:** 4 to 5 stars = positive (1), 1 to 2 stars = negative (0). 3-star reviews are dropped because they are ambiguous.
- **Class imbalance:** after cleaning, 84.3% of reviews are positive (306,376) and 15.7% negative (56,958).
- **Cleaning:** lowercase, remove HTML tags and entities and links, keep letters, digits and apostrophes. **Stop words are kept on purpose**, because words like "not" carry sentiment.
- **De-duplication:** the same review text is often copied across product variants (about 31% of labelled reviews). Duplicates are removed on the cleaned text, and 8 texts that appear with both labels are dropped.

| Step | Rows |
|---|---|
| Raw reviews | 568,454 |
| After dropping 3-star | 525,814 |
| After removing empty text | 525,813 |
| After removing conflicting texts | 525,783 |
| After removing duplicate texts | **363,334** |

![Score distribution](reports/figures/01_score_distribution.png)

## Pipeline

Each step is a notebook in `notebooks/`, and later steps reuse the code in `src/`.

| # | Notebook | What happens |
|---|---|---|
| 1 | `01_data_understanding` | Distributions, nulls, duplicates, review length, users and products |
| 2 | `02_cleaning_and_labels` | Binary labels, text cleaning, de-duplication, max length chosen from the data (200 words) |
| 3 | `03_split_and_balance` | User-level 80/10/10 split, leakage checks, balancing of the **training set only** |
| 4 | `04_tokenization` | Own tokenizer: 20,000-word vocabulary built from training data only, padding and truncation to 200 tokens |
| 5 | `05_baseline` | TF-IDF (unigrams and bigrams, 100k features) + Logistic Regression |
| 6 | `06_rnn_models` | SimpleRNN, LSTM, GRU with identical settings (run on a Colab T4 GPU) |
| 7 | `07_improving_models` | Regularization, BiGRU and BiLSTM, random search of 8 trials (Colab T4 GPU) |
| 8 | `08_final_evaluation` | Thresholds tuned on validation, one-time test scoring, bootstrap test, error analysis |

## Key design decisions

- **Split by user, not by row.** One person tends to write in a similar style, so a random row split would put the same user on both sides. Shared users, texts and duplicates between sets are all zero.
- **Balance only the training set.** Training data has 45,626 reviews per class (91,252 in total). Validation and test keep the real 84/16 mix, so they show how the models behave on real data.
- **Tune the threshold on validation.** Models trained on balanced data over-predict "negative" on real data. The best cutoffs were 0.11 to 0.23, far below 0.5, which is close to what the 84/16 class prior predicts.
- **Own tokenizer.** About 20 lines, no deprecated Keras tokenizer, and the same code runs in training and in the app, so the two cannot drift apart.
- **Padding is masked** (`mask_zero=True`), so the recurrent layers ignore it.
- **Early stopping on validation AUC**, which does not depend on a threshold.
- **Ensemble decided before looking at the test set:** the average of the baseline and tuned BiGRU probabilities.

## Results

### Model development (validation set, threshold 0.5)

| Model | Macro F1 | ROC-AUC |
|---|---|---|
| TF-IDF + Logistic Regression | 0.872 | 0.976 |
| SimpleRNN | 0.812 | 0.945 |
| LSTM | 0.839 | 0.960 |
| GRU | 0.842 | 0.967 |
| GRU, regularized | 0.838 | 0.967 |
| BiGRU | 0.846 | 0.966 |
| BiLSTM | 0.835 | 0.962 |
| **Tuned BiGRU** (embedding 128, 128 units, dropout 0.3, embedding dropout 0.4) | 0.858 | 0.972 |

GRU > LSTM > SimpleRNN, as expected. Regularization alone and the bidirectional layer changed little. Hyperparameter tuning gave the real gain. All recurrent models overfit after 2 to 3 epochs, with a training AUC near 0.99 against about 0.96 on validation.

### Final results (test set, threshold tuned on validation)

| Model | Threshold | Accuracy | Macro F1 | Neg. precision | Neg. recall | ROC-AUC |
|---|---|---|---|---|---|---|
| **Ensemble** (baseline + tuned BiGRU) | 0.22 | **0.951** | **0.904** | 0.835 | 0.840 | **0.979** |
| TF-IDF + Logistic Regression | 0.23 | 0.946 | 0.896 | 0.814 | 0.833 | 0.977 |
| Tuned BiGRU | 0.14 | 0.941 | 0.886 | 0.798 | 0.816 | 0.972 |
| GRU | 0.11 | 0.936 | 0.875 | 0.793 | 0.781 | 0.967 |
| LSTM | 0.14 | 0.929 | 0.866 | 0.751 | 0.796 | 0.962 |
| SimpleRNN | 0.14 | 0.916 | 0.840 | 0.706 | 0.756 | 0.946 |

- Test scores matched validation scores (for example the baseline scored 92.1% on test and 92.2% on validation at threshold 0.5), so the choices made on validation did not overfit it.
- Tuned BiGRU minus baseline, macro F1: **-0.010**, with a 95% bootstrap interval of -0.014 to -0.005. The baseline really is better than the BiGRU alone. The ensemble's lead over the baseline was **not** tested for significance.

![Final comparison](reports/figures/08_final_comparison.png)

![Confusion matrices](reports/figures/08_confusion_matrices.png)

![ROC curves](reports/figures/08_roc_curves.png)

## Error analysis

- **Models make different mistakes.** On the test set, 1,145 reviews are wrong for both the baseline and the BiGRU, 1,037 only for the BiGRU and 852 only for the baseline. That is why averaging helps.
- **Errors concentrate on borderline ratings:** about 25% of 2-star reviews are misclassified, 12 to 14% of 1-star, about 8.5% of 4-star and only 2 to 3% of 5-star.
- **The BiGRU is weaker on long reviews:** 12.4% errors on reviews over 200 words, against 8.3% for the baseline. Reviews are cut at 200 words, so the model never sees the end of long ones, while TF-IDF reads the whole text.
- **Many of the most confident mistakes are wrong labels, not wrong predictions.** For example, a 1-star review that praises the product, or a 5-star review that complains. This limits how high any model can score on this data.

## The app

A FastAPI backend serves one HTML page with two tabs: **Single review** (a result card with a score bar and each model's own probability) and **Upload file** (a CSV in, the same CSV out with sentiment columns added).

| Endpoint | Purpose |
|---|---|
| `GET /` | The web page |
| `GET /health` | Health check |
| `GET /limits` | Upload limits |
| `POST /predict` | One review: `{"text": "..."}` returns the label, score and each model's probability |
| `POST /predict/batch` | CSV upload. Auto-detects the review column, or accepts `text_column`. `?response_format=csv` returns the file with `sentiment` and `sentiment_score` columns added. |
| `GET /docs` | Interactive API documentation (Swagger) |

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"text": "Great coffee, will buy again!"}'

curl -X POST "http://127.0.0.1:8000/predict/batch?response_format=csv" \
     -F "file=@app/static/sample_reviews.csv" -o reviews_with_sentiment.csv
```

**Batch upload behaviour:** empty or non-text rows keep a blank sentiment instead of failing, and an existing `sentiment` column in the file is never overwritten. Files are limited to 10 MB and 10,000 rows (`MAX_ROWS` can be changed with an environment variable). Uploads are processed in memory and never stored.

**About the score.** The app shows a *display score* in which the decision threshold is shifted to exactly 0.5, so a score of 0.5 or more always means Positive. It is a ranking score, not a calibrated probability.

## Run it

### The app (no dataset needed)

The trained artifacts are in `artifacts/`, so the app runs straight after cloning.

```bash
git clone https://github.com/<your-username>/amazon-sentiment-rnn.git
cd amazon-sentiment-rnn
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-app.txt
uvicorn app.main:app --port 8000
```
Open http://127.0.0.1:8000. Developed with Python 3.13.

### Docker

```bash
docker build -t sentiment-api .
docker run --rm -p 8080:8080 sentiment-api
```
Open http://localhost:8080.

### Reproduce the whole project

```bash
pip install -r requirements.txt
python src/download_data.py       # downloads Reviews.csv from Kaggle into data/raw/
```
Then run the notebooks in order, `01` to `08`. Notebooks 06 and 07 were run on a Colab T4 GPU (the GPU is not required for the others). `data/` and `models/` are not tracked in Git, because the notebooks recreate them.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q                          # 19 tests: single review, CSV upload, error handling
python src/check_consistency.py    # app code vs the saved test-set probabilities
```
`check_consistency.py` runs 200 raw test reviews through the app code and checks that the probabilities and labels match the notebook results. The current difference is 0.000000.

## Project structure

```
amazon-sentiment-rnn/
├── app/
│   ├── main.py                    # FastAPI app
│   └── static/                    # index.html, sample_reviews.csv
├── artifacts/                     # files the app needs at runtime
│   ├── baseline_tfidf_logreg.joblib
│   ├── bigru_weights.npz          # tuned BiGRU weights, run with NumPy
│   ├── tuned_model.keras          # source model the weights were exported from
│   ├── vocab.json
│   └── thresholds.json            # decision thresholds chosen on validation
├── notebooks/                     # 01 to 08, the full pipeline
├── reports/
│   ├── figures/                   # all plots
│   ├── val_results.json           # validation scores of every model
│   ├── test_results.json          # final test scores
│   └── tuning_trials.csv          # random search trials
├── src/
│   ├── config.py                  # MAX_LEN, VOCAB_SIZE, random seed
│   ├── preprocessing.py           # cleaning, vocabulary, encoding
│   ├── predict.py                 # SentimentEnsemble (used by the API)
│   ├── numpy_bigru.py             # TensorFlow-free BiGRU inference
│   ├── export_weights.py          # one-time export of the Keras weights
│   ├── check_consistency.py
│   └── download_data.py
├── tests/test_api.py
├── Dockerfile
├── requirements.txt               # full development environment
├── requirements-app.txt           # runtime only
└── requirements-dev.txt           # test tools
```

## Limitations and future work

- **Noisy labels.** Star ratings do not always match the text, which caps the achievable score on this data.
- **Long reviews are cut at 200 words.** A longer sequence length, or keeping both ends of a long review, is the most direct fix for the BiGRU's weakness on long text.
- **Thresholds depend on the class mix.** They were tuned for about 84% positive reviews and would need retuning for different data.
- **Domain and language.** The model was trained on English food reviews and is not meant for other kinds of text.
- **Not tried:** training on all 290k training reviews with class weights, pretrained word vectors (GloVe), and a transformer model for comparison.
- **Deployment.** The app is containerized and tested locally. A free-hosting deployment is still to do.

## Tech stack

Python, pandas, NumPy, scikit-learn, TensorFlow / Keras (training), FastAPI, Uvicorn, pytest, Docker, Google Colab (GPU training).

## Data and credits

Dataset: Amazon Fine Food Reviews (J. McAuley and J. Leskovec, 2013), available on [Kaggle](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews).

## Author

Built by **Shreyas HS**. [GitHub](https://github.com/Shreyashs-dg) | [LinkedIn](https://www.linkedin.com/in/shreyas-hs-a01714343/)

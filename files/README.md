# Fake News Classifier — NLP Pipeline

## Introduction

Fake news detection is a text classification problem: given a news
article's title and body, predict whether it is **real (1)** or **fake
(0)**. This project builds a configurable pipeline to explore that
problem — different ways of turning text into numbers (feature
extraction), paired with different classifiers, compared head-to-head
on the same dataset.

Rather than hardcoding one approach, the pipeline treats **feature
extraction method** and **model** as independent, swappable choices,
so the same code trains and evaluates any combination and reports
which one performs best.

## Project map

```
nlp_project/
├── src/
│   ├── config.py       → run settings: feature method, model, hyperparameters, seed
│   ├── data.py          → load CSV, clean text (lowercase, strip punctuation/URLs)
│   ├── features.py      → BOW, TF-IDF, and Word2Vec embedding extractors
│   ├── models.py        → model factory: Logistic Regression, Linear SVM, Naive Bayes, Random Forest
│   ├── train.py         → train + evaluate ONE configuration, save artifacts
│   ├── predict.py       → apply a saved pipeline to new/validation data
│   └── experiment.py    → run every valid combination, build the leaderboard
├── artifacts/            → saved models & vectorizers (generated, git-ignored)
├── reports/leaderboard.csv → full results table (generated)
├── outputs/               → prediction CSVs (generated)
└── requirements.txt
```

## Feature extraction options

| Method | What it captures |
|---|---|
| `bow` | Raw word/n-gram counts |
| `tfidf` | Counts weighted by how distinctive a word is |
| `embedding` | Word2Vec — dense vectors capturing word meaning/similarity |

## Models

Logistic Regression · Linear SVM · Naive Bayes · Random Forest
(Naive Bayes is only paired with `bow`/`tfidf` — it requires non-negative input, which embeddings don't satisfy.)

## Results

39,942 articles, 80/20 stratified split, seed=42:

| Rank | Configuration | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| 1 | BOW + Linear SVM | 0.9961 | 0.9958 | 0.9965 | **0.9961** |
| 2 | BOW + Logistic Regression | 0.9959 | 0.9962 | 0.9955 | 0.9959 |
| 3 | TF-IDF + Linear SVM | 0.9949 | 0.9943 | 0.9955 | 0.9949 |
| 4 | BOW + Random Forest | 0.9919 | 0.9883 | 0.9955 | 0.9919 |
| 5 | TF-IDF + Random Forest | 0.9897 | 0.9859 | 0.9938 | 0.9898 |
| 6 | TF-IDF + Logistic Regression | 0.9869 | 0.9843 | 0.9895 | 0.9869 |
| 7 | Word2Vec + Logistic Regression | 0.9722 | 0.9732 | 0.9713 | 0.9722 |
| 8 | Word2Vec + Linear SVM | 0.9712 | 0.9713 | 0.9713 | 0.9713 |
| 9 | Word2Vec + Random Forest | 0.9632 | 0.9653 | 0.9610 | 0.9632 |
| 10 | BOW + Naive Bayes | 0.9602 | 0.9616 | 0.9588 | 0.9602 |
| 11 | TF-IDF + Naive Bayes | 0.9491 | 0.9531 | 0.9448 | 0.9489 |

**Best: BOW + Linear SVM.** Simple word-presence features already separate
the classes almost perfectly — this dataset's fake vs. real split is driven
by strong lexical/style markers, so richer methods (TF-IDF weighting,
Word2Vec semantics) don't add value and embeddings even blur out the exact
word signal that BOW captures directly.

## Quick start

```bash
pip install -r requirements.txt

# Train + evaluate one configuration
python -m src.train --feature bow --model svm

# Run the full grid and rebuild the leaderboard
python -m src.experiment

# Predict on new data using a trained pipeline
python -m src.predict --feature bow --model svm
```

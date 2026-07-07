"""
Train and evaluate one (feature_method, model) configuration.

Usage:
    python -m src.train --feature bow --model logreg
    python -m src.train --feature tfidf --model svm
    python -m src.train --feature embedding --model random_forest

Saves:
    artifacts/<run_name>__model.joblib
    artifacts/<run_name>__vectorizer.joblib
    artifacts/<run_name>__metrics.json
"""

import argparse
import json
import logging
import time

import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix,
)

try:
    from .config import PipelineConfig, DATA_PATH, VALID_FEATURE_METHODS, VALID_MODELS
    from .data import load_dataset
    from .features import get_feature_extractor
    from .models import get_model
except ImportError:  # pragma: no cover - allows running the file directly
    from config import PipelineConfig, DATA_PATH, VALID_FEATURE_METHODS, VALID_MODELS
    from data import load_dataset
    from features import get_feature_extractor
    from models import get_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def run(config: PipelineConfig) -> dict:
    """Train + evaluate a single configuration. Returns a metrics dict."""
    t0 = time.time()
    logger.info("=== Run: %s ===", config.run_name)

    df = load_dataset(DATA_PATH, is_training=True)
    X, y = df["content_clean"], df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y,
    )
    logger.info("Train size: %d | Test size: %d", len(X_train), len(X_test))

    # Fit feature extractor on TRAIN ONLY to avoid leakage into the test set
    extractor = get_feature_extractor(config)
    X_train_vec = extractor.fit_transform(X_train)
    X_test_vec = extractor.transform(X_test)

    model = get_model(config)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)

    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", pos_label=1
    )
    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(y_test, y_pred, target_names=["Fake (0)", "Real (1)"])

    elapsed = time.time() - t0
    logger.info("Accuracy: %.4f | Precision: %.4f | Recall: %.4f | F1: %.4f | Time: %.1fs",
                acc, precision, recall, f1, elapsed)
    logger.info("\n%s", report)

    metrics = {
        "run_name": config.run_name,
        "feature_method": config.feature_method,
        "model_name": config.model_name,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "elapsed_seconds": round(elapsed, 2),
    }

    # Persist artifacts so predict.py / experiment.py can reload this exact pipeline
    joblib.dump(model, config.artifact_path("model"))
    joblib.dump(extractor, config.artifact_path("vectorizer"))
    with open(config.artifact_path("metrics"), "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Saved artifacts for '%s' to artifacts/", config.run_name)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train the fake news classifier.")
    parser.add_argument("--feature", choices=VALID_FEATURE_METHODS, default="tfidf",
                         help="Feature extraction method")
    parser.add_argument("--model", choices=VALID_MODELS, default="logreg",
                         help="Classifier to train")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = PipelineConfig(
        feature_method=args.feature,
        model_name=args.model,
        test_size=args.test_size,
        random_state=args.seed,
    )
    run(config)


if __name__ == "__main__":
    main()

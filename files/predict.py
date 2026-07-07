"""
Apply a trained (feature_method, model) pipeline to validation_data.csv,
replacing the placeholder label 2 with the predicted class (0=fake, 1=real).

Usage:
    python -m src.predict --feature tfidf --model svm
    python -m src.predict --feature tfidf --model svm --output my_predictions.csv
"""

import argparse
import logging

import joblib

try:
    from .config import PipelineConfig, VALIDATION_PATH, OUTPUTS_DIR, \
        VALID_FEATURE_METHODS, VALID_MODELS
    from .data import load_dataset
except ImportError:  # pragma: no cover - allows running the file directly
    from config import PipelineConfig, VALIDATION_PATH, OUTPUTS_DIR, \
        VALID_FEATURE_METHODS, VALID_MODELS
    from data import load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def predict(config: PipelineConfig, output_filename: str | None = None):
    model_path = config.artifact_path("model")
    vectorizer_path = config.artifact_path("vectorizer")

    if not model_path.exists() or not vectorizer_path.exists():
        raise FileNotFoundError(
            f"No saved artifacts for '{config.run_name}'. "
            f"Run `python -m src.train --feature {config.feature_method} "
            f"--model {config.model_name}` first."
        )

    logger.info("Loading pipeline: %s", config.run_name)
    model = joblib.load(model_path)
    extractor = joblib.load(vectorizer_path)

    val_df = load_dataset(VALIDATION_PATH, is_training=False)

    X_val_vec = extractor.transform(val_df["content_clean"])
    predictions = model.predict(X_val_vec)

    val_df["label"] = predictions
    output_df = val_df[["label", "title", "text", "subject", "date"]]

    filename = output_filename or f"validation_predicted__{config.run_name}.csv"
    output_path = OUTPUTS_DIR / filename
    output_df.to_csv(output_path, index=False)

    logger.info("Predicted label distribution:\n%s", output_df["label"].value_counts().to_string())
    logger.info("Saved predictions to %s", output_path)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Predict labels for validation_data.csv")
    parser.add_argument("--feature", choices=VALID_FEATURE_METHODS, default="tfidf")
    parser.add_argument("--model", choices=VALID_MODELS, default="logreg")
    parser.add_argument("--output", default=None, help="Output filename (in outputs/)")
    args = parser.parse_args()

    config = PipelineConfig(feature_method=args.feature, model_name=args.model)
    predict(config, args.output)


if __name__ == "__main__":
    main()

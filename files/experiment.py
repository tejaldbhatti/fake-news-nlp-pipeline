"""
Run every valid (feature_method, model) combination, collect metrics,
and produce a leaderboard sorted by F1 score.

Usage:
    python -m src.experiment
"""

import logging
import pandas as pd

try:
    from .config import PipelineConfig, VALID_FEATURE_METHODS, VALID_MODELS, \
        INCOMPATIBLE_COMBINATIONS, REPORTS_DIR
    from .train import run
except ImportError:  # pragma: no cover - allows running the file directly
    from config import PipelineConfig, VALID_FEATURE_METHODS, VALID_MODELS, \
        INCOMPATIBLE_COMBINATIONS, REPORTS_DIR
    from train import run

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    results = []
    for feature_method in VALID_FEATURE_METHODS:
        for model_name in VALID_MODELS:
            if (feature_method, model_name) in INCOMPATIBLE_COMBINATIONS:
                logger.info("Skipping incompatible combo: %s + %s", feature_method, model_name)
                continue
            config = PipelineConfig(feature_method=feature_method, model_name=model_name)
            metrics = run(config)
            results.append(metrics)

    leaderboard = pd.DataFrame(results).sort_values("f1", ascending=False).reset_index(drop=True)
    leaderboard_path = REPORTS_DIR / "leaderboard.csv"
    leaderboard.to_csv(leaderboard_path, index=False)

    logger.info("\n=== LEADERBOARD (sorted by F1) ===\n%s",
                leaderboard[["run_name", "accuracy", "precision", "recall", "f1", "elapsed_seconds"]]
                .to_string(index=False))
    logger.info("Saved leaderboard to %s", leaderboard_path)

    best = leaderboard.iloc[0]
    logger.info("Best configuration: %s (F1=%.4f)", best["run_name"], best["f1"])
    return leaderboard


if __name__ == "__main__":
    main()

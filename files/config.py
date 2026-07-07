"""
Central configuration for the fake news classification pipeline.

Keeping every tunable in one dataclass makes experiments reproducible:
the exact settings used to produce a given model/result are captured
in one place and can be logged, saved, or diffed.
"""

from dataclasses import dataclass, field
from pathlib import Path


# ---- Paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_data_path(*candidates: str | Path) -> Path:
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
    return Path(candidates[0])


DATA_PATH = _resolve_data_path(
    "/mnt/user-data/uploads/data_4_.csv",
    PROJECT_ROOT / "files" / "data(4).csv",
    PROJECT_ROOT / "data(4).csv",
    PROJECT_ROOT / "files" / "data_4_.csv",
)
VALIDATION_PATH = _resolve_data_path(
    "/mnt/user-data/uploads/validation_data.csv",
    PROJECT_ROOT / "files" / "validation_data.csv",
    PROJECT_ROOT / "validation_data.csv",
)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"

for d in (ARTIFACTS_DIR, OUTPUTS_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)


VALID_FEATURE_METHODS = ("bow", "tfidf", "embedding")
VALID_MODELS = ("logreg", "svm", "naive_bayes", "random_forest")

# Naive Bayes (MultinomialNB) requires non-negative features, so it is not
# compatible with dense, mean-centered embedding vectors.
INCOMPATIBLE_COMBINATIONS = {
    ("embedding", "naive_bayes"),
}


@dataclass
class PipelineConfig:
    """All settings needed to reproduce one train/evaluate run."""

    feature_method: str = "tfidf"          # "bow" | "tfidf" | "embedding"
    model_name: str = "logreg"             # "logreg" | "svm" | "naive_bayes" | "random_forest"

    test_size: float = 0.2
    random_state: int = 42

    # Text vectorizer settings (BOW / TF-IDF)
    max_features: int = 50_000
    ngram_range: tuple = (1, 2)
    min_df: int = 2

    # Word2Vec settings (embedding)
    embedding_dim: int = 100
    w2v_window: int = 5
    w2v_min_count: int = 2
    w2v_epochs: int = 10

    run_name: str = field(init=False)

    def __post_init__(self):
        if self.feature_method not in VALID_FEATURE_METHODS:
            raise ValueError(
                f"feature_method must be one of {VALID_FEATURE_METHODS}, got {self.feature_method!r}"
            )
        if self.model_name not in VALID_MODELS:
            raise ValueError(
                f"model_name must be one of {VALID_MODELS}, got {self.model_name!r}"
            )
        if (self.feature_method, self.model_name) in INCOMPATIBLE_COMBINATIONS:
            raise ValueError(
                f"Combination {self.feature_method} + {self.model_name} is not supported "
                f"(Naive Bayes requires non-negative features)."
            )
        self.run_name = f"{self.feature_method}__{self.model_name}"

    def artifact_path(self, kind: str) -> Path:
        """kind: 'model' | 'vectorizer' | 'metrics'"""
        ext = "joblib" if kind in ("model", "vectorizer") else "json"
        return ARTIFACTS_DIR / f"{self.run_name}__{kind}.{ext}"

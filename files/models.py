"""
Model factory: maps a config.model_name to a scikit-learn estimator.

Keeping this separate from feature extraction means any model can, in
principle, be paired with any compatible feature method by changing one
config field.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

try:
    from .config import PipelineConfig
except ImportError:  # pragma: no cover - allows running the file directly
    from config import PipelineConfig


def get_model(config: PipelineConfig):
    factories = {
        "logreg": lambda: LogisticRegression(max_iter=1000, random_state=config.random_state),
        "svm": lambda: LinearSVC(random_state=config.random_state, max_iter=5000),
        "naive_bayes": lambda: MultinomialNB(),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=150, max_depth=25, random_state=config.random_state, n_jobs=-1
        ),
    }
    return factories[config.model_name]()

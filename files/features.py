"""
Feature extraction strategies.

All extractors share the same interface (fit / transform / fit_transform),
so the training pipeline can swap between them without any special-casing:

    extractor = get_feature_extractor(config)
    X_train_vec = extractor.fit_transform(X_train_text)
    X_test_vec  = extractor.transform(X_test_text)

This mirrors the scikit-learn Transformer interface on purpose, so BOW/TF-IDF
extractors are thin wrappers around sklearn, while the embedding extractor
implements the same contract manually on top of gensim's Word2Vec.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from gensim.models import Word2Vec

try:
    from .config import PipelineConfig
except ImportError:  # pragma: no cover - allows running the file directly
    from config import PipelineConfig

logger = logging.getLogger(__name__)

# gensim logs verbose per-epoch progress at INFO level; keep our own pipeline
# logs readable by raising gensim's threshold.
logging.getLogger("gensim").setLevel(logging.WARNING)


class BaseFeatureExtractor(ABC):
    name: str

    @abstractmethod
    def fit(self, texts) -> "BaseFeatureExtractor":
        ...

    @abstractmethod
    def transform(self, texts) -> np.ndarray:
        ...

    def fit_transform(self, texts) -> np.ndarray:
        self.fit(texts)
        return self.transform(texts)


class BOWExtractor(BaseFeatureExtractor):
    """Raw word-count features (bag of words)."""

    name = "bow"

    def __init__(self, config: PipelineConfig):
        self.vectorizer = CountVectorizer(
            max_features=config.max_features,
            ngram_range=config.ngram_range,
            min_df=config.min_df,
            stop_words="english",
        )

    def fit(self, texts):
        self.vectorizer.fit(texts)
        return self

    def transform(self, texts):
        return self.vectorizer.transform(texts)


class TFIDFExtractor(BaseFeatureExtractor):
    """TF-IDF weighted features."""

    name = "tfidf"

    def __init__(self, config: PipelineConfig):
        self.vectorizer = TfidfVectorizer(
            max_features=config.max_features,
            ngram_range=config.ngram_range,
            min_df=config.min_df,
            stop_words="english",
        )

    def fit(self, texts):
        self.vectorizer.fit(texts)
        return self

    def transform(self, texts):
        return self.vectorizer.transform(texts)


class Word2VecEmbeddingExtractor(BaseFeatureExtractor):
    """
    Trains a Word2Vec model on the training corpus and represents each
    document as the mean of its word vectors (a standard, lightweight way
    to get document embeddings without relying on an external pretrained
    model download).

    Out-of-vocabulary words are ignored; a document with no known words
    falls back to the zero vector.
    """

    name = "embedding"

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.model: Word2Vec | None = None

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return text.split()

    def fit(self, texts):
        tokenized = [self._tokenize(t) for t in texts]
        logger.info("Training Word2Vec (dim=%d, window=%d, min_count=%d, epochs=%d)...",
                     self.config.embedding_dim, self.config.w2v_window,
                     self.config.w2v_min_count, self.config.w2v_epochs)
        self.model = Word2Vec(
            sentences=tokenized,
            vector_size=self.config.embedding_dim,
            window=self.config.w2v_window,
            min_count=self.config.w2v_min_count,
            workers=4,
            epochs=self.config.w2v_epochs,
            seed=self.config.random_state,
        )
        logger.info("Word2Vec vocabulary size: %d", len(self.model.wv))
        return self

    def _doc_vector(self, tokens: list[str]) -> np.ndarray:
        vectors = [self.model.wv[t] for t in tokens if t in self.model.wv]
        if not vectors:
            return np.zeros(self.config.embedding_dim, dtype=np.float32)
        return np.mean(vectors, axis=0)

    def transform(self, texts) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() before transform().")
        tokenized = [self._tokenize(t) for t in texts]
        return np.vstack([self._doc_vector(toks) for toks in tokenized])


def get_feature_extractor(config: PipelineConfig) -> BaseFeatureExtractor:
    """Factory: returns the extractor matching config.feature_method."""
    extractors = {
        "bow": BOWExtractor,
        "tfidf": TFIDFExtractor,
        "embedding": Word2VecEmbeddingExtractor,
    }
    return extractors[config.feature_method](config)

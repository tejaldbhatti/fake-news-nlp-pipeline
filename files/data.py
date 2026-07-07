"""
Data loading and text preprocessing.
"""

import re
import logging
import pandas as pd

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"http\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_MULTISPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, strip URLs/emails/punctuation/digits, collapse whitespace."""
    text = str(text).lower()
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    text = _MULTISPACE_RE.sub(" ", text).strip()
    return text


def load_dataset(path: str, is_training: bool = True) -> pd.DataFrame:
    """
    Load a news CSV and add a cleaned `content_clean` column
    (title + text, cleaned). Validates the expected schema.
    """
    expected_cols = {"label", "title", "text", "subject", "date"}
    df = pd.read_csv(path)

    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset at {path} is missing expected columns: {missing}")

    n_before = len(df)
    df = df.dropna(subset=["title", "text"]).reset_index(drop=True)
    if len(df) < n_before:
        logger.warning("Dropped %d rows with missing title/text", n_before - len(df))

    df["content"] = df["title"].astype(str) + " " + df["text"].astype(str)
    df["content_clean"] = df["content"].apply(clean_text)

    if is_training:
        logger.info("Loaded %d training rows. Label distribution:\n%s",
                     len(df), df["label"].value_counts().to_string())
    else:
        logger.info("Loaded %d validation rows.", len(df))

    return df

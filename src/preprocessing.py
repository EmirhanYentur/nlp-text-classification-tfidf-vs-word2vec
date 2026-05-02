"""Text preprocessing utilities for the emotion classification pipeline."""

from __future__ import annotations

import re
from pathlib import Path

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


LABEL_NAMES = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}


def ensure_nltk_resources() -> None:
    for resource, path in [
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)


def load_emotion_split(data_dir: str | Path, split: str) -> pd.DataFrame:
    data_dir = Path(data_dir)
    file_map = {
        "train": "training.csv",
        "validation": "validation.csv",
        "test": "test.csv",
    }
    if split not in file_map:
        raise ValueError(f"Unknown split: {split!r}. Use train/validation/test.")
    df = pd.read_csv(data_dir / file_map[split])
    df["label_name"] = df["label"].map(LABEL_NAMES)
    return df


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str, remove_stopwords: bool = True, lemmatize: bool = True) -> list[str]:
    tokens = word_tokenize(text)
    if remove_stopwords:
        stop = set(stopwords.words("english"))
        tokens = [t for t in tokens if t not in stop]
    if lemmatize:
        lemmatizer = WordNetLemmatizer()
        tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return [t for t in tokens if len(t) > 1]


def preprocess_corpus(
    texts: list[str],
    remove_stopwords: bool = True,
    lemmatize: bool = True,
) -> list[list[str]]:
    ensure_nltk_resources()
    return [tokenize(clean_text(t), remove_stopwords, lemmatize) for t in texts]

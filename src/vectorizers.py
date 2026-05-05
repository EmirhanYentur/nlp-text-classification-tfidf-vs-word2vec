"""Vectorization strategies: TF-IDF (n-gram), Word2Vec, and pre-trained embeddings."""

from __future__ import annotations

import gensim.downloader as gensim_api
import numpy as np
from gensim.models import KeyedVectors, Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf(
    ngram_range: tuple[int, int] = (1, 2),
    max_features: int = 20000,
    min_df: int = 2,
) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        sublinear_tf=True,
    )


def train_word2vec(
    tokenized_corpus: list[list[str]],
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 2,
    sg: int = 1,
    epochs: int = 10,
    workers: int = 4,
    seed: int = 42,
) -> Word2Vec:
    """Train a Word2Vec model. sg=1 → Skip-gram, sg=0 → CBOW."""
    model = Word2Vec(
        sentences=tokenized_corpus,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,
        epochs=epochs,
        workers=workers,
        seed=seed,
    )
    return model


def document_vector(tokens: list[str], w2v: Word2Vec) -> np.ndarray:
    """Average the word vectors for tokens present in the model vocabulary."""
    vectors = [w2v.wv[t] for t in tokens if t in w2v.wv]
    if not vectors:
        return np.zeros(w2v.vector_size, dtype=np.float32)
    return np.mean(vectors, axis=0)


def corpus_to_w2v_matrix(
    tokenized_corpus: list[list[str]],
    w2v: Word2Vec,
) -> np.ndarray:
    return np.vstack([document_vector(t, w2v) for t in tokenized_corpus])


def load_pretrained_embedding(name: str = "glove-twitter-100") -> KeyedVectors:
    """Download (if needed) and load a pre-trained embedding via gensim downloader.

    Common choices:
      - glove-twitter-25/50/100/200  (Twitter-trained, domain-matched)
      - word2vec-google-news-300     (1.6GB, classic Word2Vec)
      - glove-wiki-gigaword-100      (Wikipedia + Gigaword)

    First call downloads (cached under ~/gensim-data/).
    """
    return gensim_api.load(name)


def corpus_to_kv_matrix(
    tokenized_corpus: list[list[str]],
    kv: KeyedVectors,
) -> np.ndarray:
    """Same averaging strategy as corpus_to_w2v_matrix but for a standalone KeyedVectors."""
    n = len(tokenized_corpus)
    dim = kv.vector_size
    matrix = np.zeros((n, dim), dtype=np.float32)
    for i, tokens in enumerate(tokenized_corpus):
        vectors = [kv[t] for t in tokens if t in kv]
        if vectors:
            matrix[i] = np.mean(vectors, axis=0)
    return matrix

# Text Classification: TF-IDF (N-gram) vs Word2Vec

Comparing classical sparse text representations (TF-IDF n-gram) with modern dense embeddings (Word2Vec, GloVe) on a 6-class emotion classification task. The goal is to test the common assumption that *modern always beats classical* — and to understand exactly **when and why** it does or doesn't.

> **TL;DR.** On a multi-class emotion dataset of short tweets, TF-IDF + LinearSVC reaches **0.868 macro F1** while a Word2Vec model trained on the same data only reaches **0.26**. A pre-trained GloVe model (2B tweets) closes about half the gap (0.51), but still loses to TF-IDF — pointing to a structural limitation of mean-pooled document vectors on short text, not just a lack of training data.

---

## Headline Results

| Representation | Best Classifier | Macro F1 (5-fold CV) | Test Accuracy |
|---|---|---:|---:|
| **TF-IDF (uni + bi)** | **LinearSVC** | **0.868** | **0.899** |
| GloVe-Twitter-100 (pretrained) | LogisticRegression | 0.509 | — |
| Word2Vec (trained on this corpus) | LogisticRegression | 0.264 | 0.497 |

![Macro F1 comparison across representations and classifiers](results/figures/f1_comparison_full.png)

The gap is even more dramatic in the confusion matrices: Word2Vec collapses minority classes (love, anger, fear, surprise) into the dominant joy/sadness classes, while TF-IDF keeps a clean diagonal.

![Confusion matrices: TF-IDF vs Word2Vec](results/figures/confusion_matrices.png)

A short academic-style writeup discussing the methodology and findings is in [`report/rapor.docx`](report/rapor.docx) (also as [`report/rapor.pdf`](report/rapor.pdf)).

---

## Why this experiment?

Most introductory NLP material implies a tidy progression: Bag-of-Words → TF-IDF → Word2Vec → Transformers, where each step strictly improves on the last. In practice, the picture is more nuanced. I wanted to see how the two classical pillars (TF-IDF + linear model) compare to dense embeddings on a setup where the dense side is at a disadvantage:

- **Short documents** (tweets averaging ~18 tokens) — averaging word vectors loses signal.
- **Imbalanced classes** (`surprise` has 9× fewer samples than `joy`) — dense models tend to collapse minorities.
- **Modest corpus size** (16k training docs) — too small to learn good Word2Vec embeddings from scratch.

This setup deliberately stress-tests Word2Vec's mean-pooling strategy. The pre-trained GloVe-Twitter run is a control: if the gap were purely about corpus size, GloVe (2B tweets) should close it. It doesn't.

---

## Setup

```bash
git clone https://github.com/EmirhanYentur/nlp-text-classification-tfidf-vs-word2vec.git
cd nlp-text-classification-tfidf-vs-word2vec
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet')"
```

The pre-trained GloVe model (~387 MB) is downloaded automatically by `gensim.downloader` on first use; it's cached under `~/gensim-data/`.

## Run the analysis

```bash
jupyter notebook notebooks/01_main_analysis.ipynb
```

The notebook produces every figure and CSV under `results/` from scratch. Random seeds are pinned to 42 for reproducibility.

---

## Pipeline

```
                       ┌────────────────────┐
                       │  dair-ai/emotion   │
                       │  20k tweets, 6 cls │
                       └─────────┬──────────┘
                                 │ NLTK pipeline
                                 │ lower → URL strip → tokenize
                                 │ stopwords → WordNet lemma
                                 ▼
            ┌────────────────────┴────────────────────┐
            ▼                    ▼                    ▼
     ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
     │   TF-IDF     │    │  Word2Vec    │    │ GloVe-Twitter│
     │ (1,2)·sublin │    │ Skip-gram·d100│    │   pretrained │
     │   max=20k    │    │   ep=10      │    │     d100     │
     └──────┬───────┘    └──────┬───────┘    └──────┬───────┘
            │                    │ mean-pool       │ mean-pool
            ▼                    ▼                  ▼
     ┌────────────────────────────────────────────────────┐
     │  4 classifiers × 5-fold StratifiedKFold            │
     │  LogReg · LinearSVC · RandomForest · MultinomialNB │
     │  metrics: accuracy / precision / recall / F1 (macro)│
     └────────────────────────────────────────────────────┘
```

## Repository layout

```
.
├── data/emotion/              CSV splits (16k / 2k / 2k)
├── notebooks/
│   └── 01_main_analysis.ipynb End-to-end analysis
├── src/
│   ├── preprocessing.py       Tokenization, cleaning, lemmatization
│   ├── vectorizers.py         TF-IDF, Word2Vec, pretrained loaders
│   ├── classifiers.py         The four classifiers
│   └── evaluation.py          Stratified CV + metric helpers
├── results/
│   ├── figures/               Plots referenced in the report and README
│   └── tables/                CSV result dumps
├── report/
│   ├── rapor.docx             Full writeup
│   └── rapor.pdf              Same, as PDF
├── requirements.txt
├── LICENSE                    MIT
└── README.md
```

## Key takeaways

- TF-IDF + linear classifiers remain a remarkably strong baseline on short, multi-class text — especially with imbalanced classes. Reaching for dense embeddings by default can hurt.
- The "Word2Vec is bad" reading is misleading. *Mean-pooled* Word2Vec is bad on short text. Pre-training scale (GloVe-Twitter, 2B tweets) recovers some of the gap but doesn't close it; the bottleneck is mostly the document-vector strategy.
- Dense representations are particularly fragile under class imbalance: confusion matrices show minority classes being absorbed into the majority, not just noisier predictions.
- These conclusions wouldn't generalize to longer documents (where averaging is less destructive) or to contextual encoders like BERT (where pooling strategies are different and learned). They're a result about *this regime*, not a verdict on embeddings in general.

## Possible next steps

- Replace mean-pooling with TF-IDF–weighted pooling, or with Doc2Vec / Paragraph Vector.
- Re-run with class weighting / SMOTE to see how much of the dense-model collapse is purely an imbalance artifact.
- Add a contextual baseline (a small distilBERT, frozen) to anchor the comparison against modern models.

## License

[MIT](LICENSE)

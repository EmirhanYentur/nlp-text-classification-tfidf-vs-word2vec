# NLP Text Classification: TF-IDF (N-gram) vs Word2Vec

İngilizce metin sınıflandırması için iki vektörleştirme yönteminin (TF-IDF tabanlı n-gram modeli ve Word2Vec) karşılaştırmalı analizi.

## Proje Özeti

Bu çalışma, **Emotion Dataset** (20.000 İngilizce Twitter mesajı, 6 duygu sınıfı) üzerinde iki farklı metin temsil yöntemini birden fazla makine öğrenmesi modeli ile değerlendirir.

**Sınıflar:** sadness, joy, love, anger, fear, surprise

**Vektörleştirme yöntemleri:**
- TF-IDF (unigram + bigram)
- Word2Vec (Gensim, 100-boyutlu, doküman = kelime vektörlerinin ortalaması)

**Sınıflandırıcılar:**
- Logistic Regression
- Linear SVM
- Random Forest
- Multinomial Naive Bayes (sadece TF-IDF için)

**Doğrulama:** 5-fold Stratified Cross-Validation
**Metrikler:** Accuracy, Precision (macro), Recall (macro), F1 (macro)

## Kurulum

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

## Veri Seti

`data/emotion/` altında 3 CSV dosyası:
- `training.csv` (16.000 satır)
- `validation.csv` (2.000 satır)
- `test.csv` (2.000 satır)

Kaynak: [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion)

## Klasör Yapısı

```
.
├── data/emotion/              # Veri seti CSV'leri
├── notebooks/                 # Jupyter analiz defterleri
├── src/                       # Modüler Python kaynak kodları
│   ├── preprocessing.py       # Tokenization, temizleme
│   ├── vectorizers.py         # TF-IDF + Word2Vec
│   ├── classifiers.py         # Model tanımları
│   └── evaluation.py          # CV + metrikler
├── results/
│   ├── figures/               # PNG grafikler
│   └── tables/                # CSV sonuç tabloları
├── report/                    # Akademik rapor
├── requirements.txt
├── LICENSE
└── README.md
```

## Çalıştırma

```bash
jupyter notebook notebooks/01_main_analysis.ipynb
```

## Akademik Bağlam

Fırat Üniversitesi - Doğal Dil İşleme dersi dönem ödevi.

## Lisans

MIT

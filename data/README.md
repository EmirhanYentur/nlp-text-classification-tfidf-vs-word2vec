# Data

## emotion/

[dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) veri setinin CSV halidir.

| Dosya | Satır | Açıklama |
|---|---|---|
| `training.csv` | 16.000 | Eğitim seti |
| `validation.csv` | 2.000 | Doğrulama seti |
| `test.csv` | 2.000 | Test seti |

### Şema

| Kolon | Tip | Anlam |
|---|---|---|
| `text` | string | Twitter mesajı (İngilizce) |
| `label` | int | 0..5 |

### Etiket Eşlemesi

| label | Duygu |
|---|---|
| 0 | sadness |
| 1 | joy |
| 2 | love |
| 3 | anger |
| 4 | fear |
| 5 | surprise |

### Sınıf Dağılımı (training)

| Sınıf | Adet | Oran |
|---|---|---|
| joy (1) | 5.362 | %33.5 |
| sadness (0) | 4.665 | %29.2 |
| anger (3) | 2.159 | %13.5 |
| fear (4) | 1.937 | %12.1 |
| love (2) | 1.304 | %8.2 |
| surprise (5) | 572 | %3.6 |

**Not:** Veri seti dengesizdir; özellikle `surprise` sınıfı oldukça az örneğe sahiptir. Modellerin değerlendirilmesinde *macro F1* kullanılması bu sebeple önemlidir.

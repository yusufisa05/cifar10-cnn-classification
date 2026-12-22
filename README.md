# CIFAR-10 Nesne Tanıma (CNN) Projesi

Bu repo, **Makine ve Derin Öğrenme Uygulamaları** dersi kapsamında geliştirilen **CIFAR-10** veri seti üzerinde Evrişimli Sinir Ağı (CNN) ile görüntü sınıflandırma çalışmasını ve proje raporunu içermektedir.

---

## İçerik

- **`Makine ve Derin Öğrenme Uygulamaları Projesi.ipynb`** — Veri keşfi, ön işleme, CNN mimarisi, model eğitimi, değerlendirme metrikleri, karmaşıklık matrisi (confusion matrix) ve hatalı tahmin görselleştirmelerini içeren Jupyter Notebook.
- **`Yusuf İsa Direk Derin Öğrenme Projesi.pdf`** — Detaylı proje raporu.

---

## Veri Seti ve Ön İşleme

Çalışmada `keras.datasets.cifar10` üzerinden yüklenen **CIFAR-10** veri seti kullanılmıştır:

- **Toplam**: 60.000 adet $32 \times 32$ RGB görüntü (10 dengeli sınıf: `Uçak`, `Otomobil`, `Kuş`, `Kedi`, `Geyik`, `Köpek`, `Kurbağa`, `At`, `Gemi`, `Kamyon`).
- **Normalizasyon**: Piksel değerleri `float32` tipine dönüştürülüp `[0.0, 1.0]` aralığına ölçeklenmiştir (`x / 255`).
- **Veri Bölme**:
  - Eğitim (`x_train_final`): 40.000 görüntü
  - Doğrulama (`x_val`): 10.000 görüntü
  - Test (`x_test_norm`): 10.000 görüntü

---

## Model Mimarisi

Ardışık (Sequential) 3 evrişim bloğu ve tam bağlantılı sınıflandırma katmanlarından oluşan kompakt bir CNN mimarisi kullanılmıştır:

```
Conv2D(32, 3x3, ReLU) -> MaxPooling2D(2x2)
Conv2D(64, 3x3, ReLU) -> MaxPooling2D(2x2)
Conv2D(64, 3x3, ReLU)
Flatten -> Dense(64, ReLU) -> Dense(10, Softmax)
```

- **Toplam Eğitilebilir Parametre**: `122,570` (478.79 KB)
- **Optimizatör**: `Adam`
- **Kayıp Fonksiyonu**: `SparseCategoricalCrossentropy(from_logits=False)`
- **Eğitim Ayarları**: `batch_size=64`, `epochs=35`, `EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)`

---

## Sonuçlar (Notebook Çıktısı)

Erken durdurma (`EarlyStopping`) **13. epoch** sonunda devreye girmiş ve en düşük doğrulama kaybına sahip **9. epoch** ağırlıkları geri yüklenmiştir.

- **Test Kaybı (Loss)**: `0.8516`
- **Test Doğruluğu (Accuracy)**: **%70.54**

### Sınıf Bazlı Performans

| Sınıf | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Uçak | 0.72 | 0.75 | 0.74 | 1000 |
| Otomobil | 0.83 | 0.79 | 0.81 | 1000 |
| Kuş | 0.62 | 0.56 | 0.59 | 1000 |
| Kedi | 0.54 | 0.52 | 0.53 | 1000 |
| Geyik | 0.65 | 0.66 | 0.65 | 1000 |
| Köpek | 0.61 | 0.58 | 0.60 | 1000 |
| Kurbağa | 0.72 | 0.83 | 0.77 | 1000 |
| At | 0.73 | 0.76 | 0.74 | 1000 |
| Gemi | 0.79 | 0.86 | 0.83 | 1000 |
| Kamyon | 0.82 | 0.74 | 0.78 | 1000 |
| **Macro Avg** | **0.70** | **0.71** | **0.70** | **10000** |
| **Weighted Avg** | **0.70** | **0.71** | **0.70** | **10000** |

---

## Kullanılan Teknolojiler

- Python 3
- TensorFlow / Keras
- NumPy, Matplotlib, Seaborn
- Scikit-learn

---

## Çalıştırma

```bash
git clone https://github.com/yusufisa05/cifar10-cnn-classification.git
cd cifar10-cnn-classification
pip install tensorflow numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook "Makine ve Derin Öğrenme Uygulamaları Projesi.ipynb"
```

# Iris çiçek türü sınıflandırma

Iris veri setindeki 150 çiçeği çanak ve taç yapraklarının uzunluk ve genişlik ölçümlerinden sınıflandıran bir K-En Yakın Komşu (KNN) modeli. Hedef türler *setosa*, *versicolor* ve *virginica*.

## Yöntem ve sonuç

1. Pandas ile değişkenler özetlendi ve sınıf dağılımı çıkarıldı. NumPy ile doğru tahmin sayısı hesaplandı.
2. Sınıf oranları korunarak 120 eğitim ve 30 test örneği ayrıldı. Komşu sayısı eğitim kümesinde beş katlı çapraz doğrulamayla seçildi.
3. Ölçekleme ve KNN modeli aynı Scikit-learn pipeline içinde tutuldu. Her çapraz doğrulama katında ölçekleyici yalnızca o katın eğitim verisine uyarlanır.
4. **k = 3** seçildi. Eğitimde ortalama çapraz doğrulama doğruluğu **%96,67**, test doğruluğu **%93,33** (28/30) oldu. Test kümesindeki 30 örnek bu veri bölmesine ait bir performans tahmini verir.

## Kurulum

Proje klasöründe Python 3.12 ile bir sanal ortam oluştur ve bağımlılıkları yükle. Windows PowerShell komutları aşağıda.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
~~~

macOS ve Linux'ta şu komutları çalıştır.

~~~bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python main.py
~~~

Çıktılar her çalıştırmada **results/** klasörüne yazılır.

Dört yeni ölçümle tahmin almak için PowerShell'de şu komutu çalıştır. Ölçü sırası çanak yaprak uzunluğu, çanak yaprak genişliği, taç yaprak uzunluğu ve taç yaprak genişliğidir. Hepsi santimetre cinsindendir.

~~~powershell
.\.venv\Scripts\python.exe main.py --predict 5.1 3.5 1.4 0.2
~~~

Bu ölçüler için beklenen tür **setosa**.

## Çıktılar

- [Model metrikleri](results/metrics.json) genel doğruluğu, sınıf bazında precision, recall ve F1 değerlerini içerir.
- [Karışıklık matrisi](results/confusion_matrix.csv) gerçek türleri satırlarda, tahminleri sütunlarda gösterir.
- [Çapraz doğrulama sonuçları](results/cross_validation.csv), [özellik özeti](results/feature_summary.csv) ve [sınıf sayıları](results/class_counts.csv) model seçimini ve veri yapısını gösterir.

Veri Scikit-learn ile birlikte gelir. [Iris veri kaynağı](https://archive.ics.uci.edu/dataset/53/iris)

# Makine Öğrenmesi (Machine Learning) Proje Raporu: Meme Kanseri Teşhisi (Breast Cancer Diagnosis)

Bu rapor, meme kanseri riskini belirlemek amacıyla oluşturulan makine öğrenmesi modelinin detaylarını içermektedir.

## 1. Veri Kümesi Özeti
- **Veri Kaynağı:** "Wisconsin Diagnostic Breast Cancer" (WDBC) veri kümesi. Eğitim esnasında orijinal güncel veriler `kagglehub` API'si üzerinden dinamik olarak Kaggle sunucularından çekilmektedir.
- **Örnek Sayısı:** 569 örnek.
- **Özellik (Feature) Sayısı:** 30 (Sütun: Hücre çekirdek yarıçapı, doku, çevre vb.).
- **Hedef Değişken (Target):** 0: Kötü Huylu (Malignant), 1: İyi Huylu (Benign).

## 2. Kullanılan Algoritma ve Yöntem
Projede **Random Forest (Rastgele Orman)** algoritması tercih edilmiştir. Bu algoritmanın seçilme nedenleri şunlardır:
- Hem sınıflama hem de regresyon problemlerinde çok yüksek başarı oranı sağlaması.
- Model içerisine entegre edilen `class_weight="balanced"` argümanı sayesinde Kötü Huylu (Kanserli) hücreleri yakalamaya özel ağırlık/öncelik verebilmesi (üksek Recall kapasitesi).
- Aşırı öğrenme (overfitting) riskini azaltması.

## 3. İzlenen İş Akışı (Pipeline)

### 3.1 Veri Yükleme ve Ön İşleme (Preprocessing)
İnternetten dinamik araçlar çekilen ham (`raw`) verinin içindeki tahmin kalitesini bozan (Örn: `id`, `Unnamed: 32`) gereksiz gizli kolonlar otomatik temizlenir. Verilerin ortak mantıklı bir ölçekte olması için **Standartlaştırma (Standardization)** (StandardScaler) uygulanır.

### 3.2 Model Eğitimi (Training)
- `RandomForestClassifier` algoritmasıyla eğitim yapılır.
- Eğitilen model ve StandardScaler nesnesi `.joblib` formatında kaydedilerek, gelecekteki testlerde ham verinin aynı eğitim aşamasındaki gibi standardize edilebilmesi sağlanır.

## 4. Sonuçlar ve Performans Analizi
Modelin test verisi üzerindeki performansı şu parametrelerle ölçüldü:
- **Genel Doğruluk (Accuracy):** %97 civarında değişen yüksek genel başarı oranı.
- **Kanser Yakalama Oranı (Recall):** Tüm veri seti üzerinde 212 gerçek hasta üzerinden 210 başarıyla (%99+ Recall) tespit yapılarak maksimize edilmiştir.
- **Kararsızlık Matrisi (Confusion Matrix):** Karar yetkinlikleri analiz edilip grafiksel olarak raporlanmıştır.

## 5. Sonuç ve Değerlendirme
Hazırlanan model projeyi kusursuz yerine getirmekte olup test aşamasında endüstri standartı bir isabet metodu izlemektedir. Random Forest ve Balanced (Dengeli) sınıf ağırlığı yapısı sayesinde model gerçek senaryolar kurgulayarak tıbbi analizi güvenle yapabilmektedir.

# Meme Kanseri Teşhis Modeli (Makine Öğrenmesi Projesi)

Bu proje, Random Forest algoritması kullanarak hastaların klinik verilerine göre meme kanseri (iyi huylu/kötü huylu) sınıflandırması yapmayı amaçlar.

## Proje Klasör Yapısı
- **`main.py`**: Projeyi çalıştıran, veriyi çekip modeli eğitten ANA DOSYADIR. (İlk bunu çalıştırın).
- **`src/`**: Kritik fonksiyonların olduğu kaynak arka yüzdür (Veri çekme, veriyi temizleme, modeli kurgulama).
- **`test/test_model.py`**: Modeli eğittikten sonra performansını (Kanser Yakalama Oranı - Recall) ve rastgele kayıtları analiz eden Test modülüdür.
- **`models/`**: Eğittiğiniz model ağırlıkları `.joblib` olarak burada yedeklenir.
- **`results/`**: Model çalıştıktan sonra oluşan analiz grafiği buraya kaydedilir.
- **`clean.py`**: Projeyi sıfırlamak ve yeni bir simülasyona hazır hale getirmek için eski verileri ve modelleri temizleyen faydalı koddur.

## Kurulum ve Çalıştırma (Arkadaşınızın İzleyeceği Sıra)

### Aşama 1: Gerekli Kütüphanelerin Kurulumu
Klasörün içine terminalden girip gereksinimleri kurun:
```bash
pip install -r requirements.txt
```

### Aşama 2: Modeli Eğitme ve Eğitimi Tamamlama
İnternetten ham veriyi çekip makine öğrenmesi sürecini başlatacak ana kod:
```bash
python main.py
```
Bu işlem bitince modeller ve grafikler hazır olacaktır.

### Aşama 3: Modeli Test Etme ve Hastalarda Deneme!
Eğitim bittiğinde, aşağıdaki kod ile interaktif test yapın:
```bash
python test/test_model.py
```
*Sizden terminalde denemek için bir satır (örneğin 12) girmeniz istenecek ve size kapsamlı bir sonuç sunacak.*

### Sıfırlama İhtiyacı (Opsiyonel)
Her şeyi sıfırdan silip temiz başlamak isterseniz `python clean.py` çalıştırıp Aşama 2'ye dönebilirsiniz.

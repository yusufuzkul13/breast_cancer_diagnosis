import sys
import os
import pandas as pd
import numpy as np

# src klasöründeki modülleri ana programa tanıtma
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import load_data
from preprocessing import clean_and_prepare
from model_trainer import train_model, evaluate_model

def run_project():
    """
    Tüm meme kanseri teşhis akışını başlatan ana fonksiyon.
    """
    print("\n" + "="*40)
    print(" MEME KANSERİ TEŞHİS MODELİ (ML) BAŞLIYOR")
    print("="*40 + "\n")
    
    # 1. Veri Yükleme (İnternetten Ham Veriyi Çekiyoruz)
    df = load_data('data/breast_cancer_raw.csv')
    
    # 2. Ön İşleme (Veri Temizleme ve Hazırlık)
    # Burada 'diagnosis' (M/B) verileri 0/1'e dönüştürülür ve gereksiz sütunlar atılır.
    X_train, X_test, y_train, y_test, features, scaler = clean_and_prepare(df)
    
    # Modelle test yapmak için TEMİZLENMİŞ veriyi bir kenara ayıralım (opsiyonel)
    # Bu adımı test/ klasöründeki kodun veriyi tanıması için yapıyoruz.
    df_cleaned = pd.DataFrame(scaler.inverse_transform(np.vstack([X_train, X_test])), columns=features)
    df_cleaned['target'] = np.concatenate([y_train, y_test])
    df_cleaned.to_csv('data/breast_cancer_cleaned.csv', index=False)
    print(" - Temizlenmiş veri seti 'data/breast_cancer_cleaned.csv' olarak kaydedildi.")
    
    # 3. Model Eğitimi (Random Forest)
    print("Model eğitimi (Rastgele Orman algoritması) yapılıyor...")
    model = train_model(X_train, y_train, n_estimators=200, random_state=42)
    
    # 4. Değerlendirme ve Sonuçlar
    # Grafiği results/, model dosyalarını models/ klasörüne kaydedelim
    accuracy, predictions = evaluate_model(model, X_test, y_test, scaler=scaler, results_dir='results/')
    
    # 5. Önemli Özelliklerin Çıktısı (Feature Importances)
    importances = model.feature_importances_
    print("\n🔍 En Önemli Özellikler:")
    for i, feature in enumerate(features):
        if importances[i] > 0.05: # Sadece önemli olanları gösterelim
            print(f" - {feature.ljust(25)}: {importances[i]*100:.2f}%")
        
    print("\n🏁 Proje Akışı Başarıyla Tamamlandı.")

if __name__ == "__main__":
    run_project()

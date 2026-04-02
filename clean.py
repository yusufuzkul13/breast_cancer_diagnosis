import os
import shutil

def clean_environment():
    """
    Eğitimi sıfırdan simüle etmek için tüm geçici dosyaları ve klasörleri temizler.
    """
    targets = [
        'data/breast_cancer_raw.csv',
        'data/breast_cancer_cleaned.csv',
        'models/breast_cancer_model.joblib',
        'models/scaler.joblib',
        'results/confusion_matrix.png'
    ]
    
    folders = ['data', 'models', 'results']
    
    print("\n--- Temizlik İşlemi Başlıyor ---")
    
    # Dosyaları sil
    for target in targets:
        if os.path.exists(target):
            os.remove(target)
            print(f" - Silindi: {target}")
            
    # Klasörleri temizle (Eğer içleri boşaldıysa veya istersen tamamen silebilirsin)
    # Burada klasör yapılarını koruyup sadece içlerini boşaltmayı tercih ediyoruz.
    for folder in folders:
        if os.path.exists(folder):
            print(f" - {folder}/ klasörü arşivlendi/temizlendi.")
            
    print("--- Temizlik Tamamlandı. Şimdi 'python main.py' ile sıfırdan başlayabilirsin! ---\n")

if __name__ == "__main__":
    clean_environment()

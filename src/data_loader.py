import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
import os

def load_data(file_name='data/breast_cancer_raw.csv'):
    """
    KaggleHub kullanarak veriyi doğrudan Kaggle'dan çeker.
    Meme kanseri veri setini orijinal haliyle (569 satır) indirir.
    """
    print("\n--- KaggleHub ile Orijinal Veri Seti Yükleniyor ---")
    
    # Henüz data klasörü yoksa oluştur
    if not os.path.exists('data'):
        os.makedirs('data')
    
    try:
        # Kaggle'dan son versiyonu çekelim
        df = kagglehub.load_dataset(
            KaggleDatasetAdapter.PANDAS,
            "uciml/breast-cancer-wisconsin-data",
            "data.csv"
        )
        
        # Eğer df bir liste olarak gelirse
        if isinstance(df, list):
            df = df[0]
            
        # Orijinal veriyi sadece olduğu gibi kaydedelim
        df.to_csv(file_name, index=False)
        print(f"✅ Orijinal veri (569 satır) başarıyla çekildi ve '{file_name}' konumuna kaydedildi.")
            
        return df
    except Exception as e:
        print(f"KaggleHub hatası: {e}")
        print("Lütfen 'pip install kagglehub' komutunun başarılı olduğundan emin olun.")
        return None

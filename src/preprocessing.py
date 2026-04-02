import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def clean_and_prepare(df, test_size=0.2, random_state=42):
    """
    HAM VERİYİ TEMİZLEME VE HOCANIN İSTEDİĞİ HALE GETİRME ADIMLARI
    Bu kısım, ödevde yapılan veri temizliği işlemlerini gösterir.
    """
    print("\n--- Veri Temizleme İşlemleri Başladı ---")
    
    # 1. Önce gereksiz sütunları atalım (Örn: 'id', 'Unnamed: 32')
    if 'id' in df.columns:
        print(" - 'id' sütunu tahmin için gereksiz olduğundan kaldırıldı.")
        df = df.drop('id', axis=1)
        
    if 'Unnamed: 32' in df.columns:
        print(" - Boş olan 'Unnamed: 32' sütunu kaldırıldı.")
        df = df.drop('Unnamed: 32', axis=1)
    
    # 2. 'diagnosis' (hedef) sütunundaki verileri sayısal yapalım (M -> 0, B -> 1)
    # Burada 0: Kötü Huylu (Malignant), 1: İyi Huylu (Benign)
    if 'diagnosis' in df.columns:
        print(" - 'diagnosis' (M/B) verileri sayısal formata (0/1) çevrildi.")
        df['target'] = df['diagnosis'].map({'M': 0, 'B': 1})
        df = df.drop('diagnosis', axis=1)
    elif 'target' not in df.columns:
        # Eğer zaten target varsa (yükleme anında eklenmişse) devam et
        pass
        
    # 3. Boş değer kontrolü ve temizliği (Varsa doldurma)
    null_count = df.isnull().sum().sum()
    if null_count > 0:
        print(f" - {null_count} adet boş değer bulundu ve medyan ile dolduruldu.")
        df = df.fillna(df.median())
    else:
        print(" - Veri setinde şans eseri hiç boş değer bulunmuyor (Temiz).")
    
    # Bağımsız değişkenler ve hedef değişken
    X = df.drop('target', axis=1)
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    
    # Standartlaştırma (Eğitim için veriyi ölçeklendirme)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("--- Veri Hazırlama Başarıyla Tamamlandı ---\n")
    return X_train_scaled, X_test_scaled, y_train, y_test, X.columns, scaler

import joblib
import pandas as pd
import numpy as np
import os
import sys

# Dosya yollarını doğru bulmak için üst klasöre göre ayarlama yapalım
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, 'models')
DATA_PATH = os.path.join(BASE_DIR, 'data', 'breast_cancer_cleaned.csv')

def load_prediction_tools():
    """
    Kayıtlı model ve ölçekleyiciyi (scaler) models klasöründen yükler.
    """
    model_path = os.path.join(RESULTS_DIR, 'breast_cancer_model.joblib')
    scaler_path = os.path.join(RESULTS_DIR, 'scaler.joblib')
    
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print("\n[HATA] Kayıtlı model dosyaları bulunamadı!")
        print("Lütfen önce ana dizindeki 'main.py' dosyasını çalıştırarak modeli eğitin.")
        return None, None
        
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler

def evaluate_on_full_dataset(model, scaler, df):
    """
    Tüm dataset üzerinde model performansını ölçer.
    Özellikle kanserli (Malignant) hastaları ne kadar doğru bulduğunu hesaplar.
    """
    X = df.drop('target', axis=1)
    y = df['target'].values

    X_scaled = scaler.transform(X)
    y_pred = model.predict(X_scaled)

    # Kanserli sınıf = 0 (senin mappingine göre)
    malignant_mask = (y == 0)

    total_malignant = malignant_mask.sum()
    correct_malignant = ((y_pred == 0) & malignant_mask).sum()

    recall_malignant = correct_malignant / total_malignant

    print("\n" + "="*50)
    print("📊 TÜM VERİ SETİ DEĞERLENDİRME")
    print("="*50)

    print(f"🧬 Toplam Kanserli Hasta (Gerçek): {total_malignant}")
    print(f"✅ Doğru Tespit Edilen Kanserli : {correct_malignant}")
    print(f"🎯 Kanser Yakalama Oranı (Recall): %{recall_malignant*100:.2f}")

def run_test_on_sample():
    """
    Veri setinden rastgele bir örnek seçer ve modelin tahminini test eder.
    """
    model, scaler = load_prediction_tools()
    if not model: return

    if not os.path.exists(DATA_PATH):
        print(f"\n[HATA] Veri seti bulunamadı: {DATA_PATH}")
        return
        
    df = pd.read_csv(DATA_PATH)
    
    print("\n" + "="*50)
    print(" 🏥 MEME KANSERİ MODEL TEST SİSTEMİ (Kayıtlı Modül)")
    print("="*50)
    
    try:
        idx = int(input(f"Test etmek istediğiniz satır numarasını girin (0-{len(df)-1}): "))
    except ValueError:
        idx = 0
        print("Geçersiz giriş, varsayılan 0 kullanılıyor.")

    # Veriyi hazırlama
    sample = df.iloc[idx]
    true_label = int(sample['target'])
    features = pd.DataFrame([sample.drop('target')])
    
    # Ölçeklendirme ve Tahmin
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]
    prob = model.predict_proba(features_scaled)[0]
    
    label_map = {0: "KÖTÜ HUYLU (Malignant)", 1: "İYİ HUYLU (Benign)"}
    
    print("\nSONUÇLAR:")
    print(f"📊 GERÇEK DURUM : {label_map[true_label]}")
    print(f"🤖 MODEL TAHMİNİ: {label_map[prediction]}")
    print(f"🎯 GÜVEN ORANI  : %{max(prob)*100:.2f}")
    
    if true_label == prediction:
        print("\n✅ Model BAŞARILI: Tahmin ve gerçek durum aynı.")
    else:
        print("\n❌ Model BAŞARISIZ: Yanlış teşhis.")
        
    evaluate_on_full_dataset(model, scaler, df)

if __name__ == "__main__":
    run_test_on_sample()

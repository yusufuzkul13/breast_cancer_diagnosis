from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

def train_model(X_train, y_train, n_estimators=100, max_depth=None, random_state=42):
    """
    Rastgele Orman (Random Forest) modelini eğitir.
    Meme kanseri verisi için hiperparametreleri optimize edilmiş başlangıç.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators, 
        max_depth=max_depth, 
        random_state=random_state,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test, scaler=None, results_dir='results/'):
    """
    Model performasını test verisi üzerinde değerlendirir.
    Confusion matrix (Kararlar matrisi) grafiğini kaydeder.
    Modeli ve Scaler'ı ileride kullanmak üzere 'results/' klasörüne kaydeder.
    """
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"\nModel Başarı Oranı (Accuracy): %{acc*100:.2f}")
    
    # Raporlama işlemleri
    print("\nSınıflandırma Raporu:")
    print(classification_report(y_test, y_pred))
    
    # Karışıklık Matrisi (Grafik Olarak Kaydetme)
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens')
    plt.title('Karışıklık Matrisi (Breast Cancer Diagnosis)')
    plt.xlabel('Tahmin Edilen Sınıf (0:Kötü, 1:İyi)')
    plt.ylabel('Gerçek Sınıf')
    
    plot_path = os.path.join(results_dir, 'confusion_matrix.png')
    plt.savefig(plot_path)
    print(f"\nGrafik görseli '{plot_path}' konumuna kaydedildi.")
    
    # MODELLERİ KAYDETME (Test etmek için kullanacağız)
    # Model dosyalarını 'models/' klasörüne kaydedelim
    if not os.path.exists('models'):
        os.makedirs('models')
        
    model_path = os.path.join('models', 'breast_cancer_model.joblib')
    scaler_path = os.path.join('models', 'scaler.joblib')
    
    joblib.dump(model, model_path)
    if scaler:
        joblib.dump(scaler, scaler_path)
    
    print(f"Eğitilmiş model '{model_path}' olarak kaydedildi.")
    
    return acc, y_pred

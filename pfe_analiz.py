import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, recall_score, confusion_matrix
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

print("--- 🚀 PFE: Duyarlılığı (Recall) Artırılmış Model Eğitimi Başladı ---")

# 1. VERİ YÜKLEME
df = pd.read_csv('data.csv')

# 2. VERİ AYRIŞTIRMA
target_col = 'class' 
y = df[target_col]
X = df.drop(columns=[target_col])

# 3. EKSİK VERİLERİ DOLDURMA VE ÖLÇEKLENDİRME
# Modeli profesyonel seviyeye taşımak için verileri ölçeklendiriyoruz
imputer = SimpleImputer(strategy='median')
scaler = StandardScaler()

X_imputed = imputer.fit_transform(X)
X_scaled = scaler.fit_transform(X_imputed)

# 4. MODEL EĞİTİMİ (Agresif Recall Ayarları)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Sınıf 1'e (İflas) 12 kat ağırlık vererek modelin 'iflası kaçırmamasını' sağlıyoruz
model = RandomForestClassifier(
    n_estimators=200, 
    class_weight={0: 1, 1: 12}, 
    max_depth=12,               
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1                   
)
model.fit(X_train, y_train)

# 5. EŞİK DEĞERİ (THRESHOLD) MÜDAHALESİ
# Normalde %50 olan barajı %30'a çekerek duyarlılığı (Recall) zıplatıyoruz
y_probs = model.predict_proba(X_test)[:, 1]
custom_threshold = 0.30 
y_pred_boosted = (y_probs >= custom_threshold).astype(int)

# 6. SONUÇ RAPORU
print(f"\n✅ Genel Doğruluk (Accuracy): %{accuracy_score(y_test, y_pred_boosted)*100:.2f}")
print(f"🎯 Duyarlılık (Recall - İflas Yakalama): %{recall_score(y_test, y_pred_boosted)*100:.2f}")
print("\n--- Detaylı Sınıflandırma Raporu ---")
print(classification_report(y_test, y_pred_boosted))

# 7. KAYDETME (Paketleme)
joblib.dump(model, 'pfe_model.pkl')
joblib.dump(imputer, 'pfe_imputer.pkl')
joblib.dump(scaler, 'pfe_scaler.pkl') # Scaler'ı da kaydetmeyi unutma!
joblib.dump(X.columns.tolist(), 'pfe_features.pkl')

print("\n--- ✅ BAŞARILI: Yeni Nesil 'İflas Avcısı' Model Kaydedildi ---")
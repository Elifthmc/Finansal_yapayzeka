import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler # Veriyi düzene sokmak için
from sklearn.metrics import accuracy_score, f1_score, recall_score
# Algoritmalar
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

# 1. VERİ HAZIRLIĞI
data = pd.read_csv('data.csv')
X = data.drop('class', axis=1)
y = data['class']

# Eksik verileri doldur
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X)

# --- ÖNEMLİ: VERİ ÖLÇEKLENDİRME (Scaling) ---
# Lojistik Regresyon ve SVM için hayati önem taşır
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 2. MODEL LİSTESİ (Daha dayanıklı hale getirildi)
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000), # Adım sayısını artırdık
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(n_estimators=100),
    "SVM": SVC(probability=True),
    "KNN": KNeighborsClassifier(),
    "Gradient Boosting": GradientBoostingClassifier(),
    "Neural Network (MLP)": MLPClassifier(max_iter=1000, hidden_layer_sizes=(100, 50)),
    "Extra Trees": ExtraTreesClassifier()
}

# 3. YARIŞMAYI BAŞLAT
results = []
print("🚀 Modeller 'Standartlaştırılmış Veri' ile eğitiliyor...")

for name, model in models.items():
    try:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        rec = recall_score(y_test, preds)
        
        results.append({"Model": name, "Accuracy": acc, "F1-Score": f1, "Recall": rec})
        print(f"✅ {name} tamamlandı.")
    except Exception as e:
        print(f"❌ {name} eğitilirken hata oluştu: {e}")

# 4. TABLO
df_results = pd.DataFrame(results).sort_values(by="F1-Score", ascending=False)
print("\n--- MODEL KARŞILAŞTIRMA TABLOSU ---")
print(df_results)
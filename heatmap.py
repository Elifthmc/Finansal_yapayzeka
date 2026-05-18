import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.impute import SimpleImputer

print("--- 🚀 PFE: Yeni Nesil Isı Haritası Hazırlanıyor ---")

try:
    df = pd.read_csv('data.csv')
    target = 'class'

    # 1. VERİ TEMİZLİĞİ (Winsorization %5-%95)
    # Finansal uç değerlerin ısı haritasını bozmasını engelliyoruz
    df_clean = df.copy()
    for col in df_clean.columns:
        if col != target:
            upper_limit = df_clean[col].quantile(0.95)
            lower_limit = df_clean[col].quantile(0.05)
            df_clean[col] = np.clip(df_clean[col], lower_limit, upper_limit)

    # 2. EKSİK VERİLERİ DOLDURMA
    imputer = SimpleImputer(strategy='median')
    df_imputed = pd.DataFrame(imputer.fit_transform(df_clean), columns=df_clean.columns)

    # 3. KRİTİK RASYOLARI SABİTLEME
    # Panelde kullandığımız 6 ana rasyo + A27
    dashboard_features = ['A1', 'A3', 'A8', 'A9', 'A24', 'A46', 'A27']
    
    # Class ile en yüksek korelasyonu olan diğer 8 rasyoyu bulalım
    correlations = df_imputed.corr(method='spearman')[target].abs().sort_values(ascending=False)
    top_others = correlations.drop(labels=[target] + dashboard_features, errors='ignore').head(8).index.tolist()

    # Final listesini birleştir (Toplam 15-16 rasyo)
    final_features = [target] + dashboard_features + top_others
    # Mükerrer kayıtları temizle
    final_features = list(dict.fromkeys(final_features))

    # 4. ISI HARİTASI OLUŞTURMA
    final_corr_matrix = df_imputed[final_features].corr(method='spearman')

    plt.figure(figsize=(18, 14))
    # 'RdYlGn' (Kırmızı-Sarı-Yeşil) paleti finansal risk analizi için daha uygundur
    sns.heatmap(final_corr_matrix, annot=True, cmap='RdYlGn', fmt='.2f', linewidths=0.5, center=0)
    
    plt.title('PFE: Stratejik Finansal Rasyolar Arasındaki Korelasyon Matrisi', fontsize=16)
    plt.xticks(rotation=45)
    
    print(f"\n✅ BAŞARILI: Dashboard rasyoları ve en kritik {len(top_others)} rasyo haritaya işlendi.")
    plt.show()

except Exception as e:
    print(f"❌ Hata: {e}")
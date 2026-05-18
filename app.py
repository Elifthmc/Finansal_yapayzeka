import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# 1. VARLIKLARIN YÜKLENMESİ
@st.cache_resource
def load_all_assets():
    try:
        model = joblib.load('pfe_model.pkl')
        imputer = joblib.load('pfe_imputer.pkl')
        scaler = joblib.load('pfe_scaler.pkl')
        features = joblib.load('pfe_features.pkl')
        base_vals = imputer.statistics_.reshape(1, -1)
        return model, scaler, features, base_vals, None
    except Exception as e:
        return None, None, None, None, str(e)

model, scaler, feature_names, median_values, error_msg = load_all_assets()

st.set_page_config(page_title="PFE | Advanced CFO Dashboard", layout="wide", page_icon="🏦")

if error_msg:
    st.error(f"❌ Kritik Hata: {error_msg}")
    st.stop()

# ---------------------------------------------------------
# 2. YAN MENÜ: GENİŞLETİLMİŞ VERİ GİRİŞİ
# ---------------------------------------------------------
with st.sidebar:
    st.title("🏦 Veri Giriş Merkezi")
    st.markdown("Şirketin güncel finansal değerlerini giriniz.")
    
    with st.expander("📊 Kârlılık ve Verimlilik", expanded=True):
        a1 = st.number_input("A1: Net Kâr / Toplam Varlıklar", value=0.05)
        a9 = st.number_input("A9: Satışlar / Toplam Varlıklar", value=0.80)
        a24 = st.number_input("A24: Brüt Kâr / Toplam Varlıklar", value=0.20)

    with st.expander("⚖️ Borç ve Likidite", expanded=True):
        a3 = st.number_input("A3: İşletme Sermayesi / Toplam Varlıklar", value=0.30)
        a8 = st.number_input("A8: Özkaynak / Toplam Borçlar", value=1.50)
        a46 = st.number_input("A46: Likidite Oranı", value=1.20)

    st.markdown("---")
    wage_hike = st.slider("⚠️ Stres Testi: Maliyet Artış Senaryosu (%)", 0, 100, 25)

# ---------------------------------------------------------
# 3. ANALİZ VE TAHMİN MANTIĞI
# ---------------------------------------------------------
def analyze_risk(h_val, inputs):
    # Temiz veri çerçevesi
    df = pd.DataFrame(median_values, columns=feature_names)
    
    # Girişleri yerleştir
    for key, val in inputs.items():
        df[key] = val
    
    # Simülasyon Etkisi: Maliyet artışı nakit gücünü ve kârı doğrudan vurur
    df['A1'] = df['A1'] * (1 - (h_val/100))
    df['A3'] = df['A3'] * (1 - (h_val/100))
    df['A58'] = df['A58'] * (1 + (h_val/100) * 1.5)
    
    df_scaled = scaler.transform(df)
    prob = model.predict_proba(df_scaled)[0][1] * 100
    return round(prob, 2)

input_dict = {'A1': a1, 'A9': a9, 'A24': a24, 'A3': a3, 'A8': a8, 'A46': a46}
current_risk = analyze_risk(wage_hike, input_dict)

# ---------------------------------------------------------
# 4. GÖRSELLEŞTİRME: YENİ GRAFİKLER
# ---------------------------------------------------------
st.title("🚀 Sanal CFO | Stratejik Karar Destek Paneli")

tab1, tab2 = st.tabs(["🎯 Risk Teşhisi", "🕸️ Finansal Profil Analizi"])

with tab1:
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.metric("Tahmini İflas Olasılığı", f"%{current_risk}", delta=f"%{wage_hike} Zam Etkisi", delta_color="inverse")
        
        # Risk Durum Kartı
        if current_risk >= 30:
            st.error("### YÜKREK RİSK\nFinansal tamponlar yetersiz. Borç yapılandırması önerilir.")
        else:
            st.success("### GÜVENLİ BÖLGE\nİşletme dış şoklara karşı dirençli.")

        # Gauge Chart
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number", value = current_risk,
            gauge = {'axis': {'range': [0, 100]}, 'bar': {'color': "#1f77b4"},
                     'steps' : [{'range': [0, 30], 'color': "green"}, {'range': [30, 100], 'color': "red"}]}))
        fig_gauge.update_layout(height=250)
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col2:
        st.subheader("📉 Stres Testi Eğrisi")
        h_range = np.linspace(0, 100, 50)
        risks = [analyze_risk(h, input_dict) for h in h_range]
        fig_line = px.area(x=h_range, y=risks, labels={'x':'Maliyet Artışı (%)', 'y':'Risk (%)'},
                           color_discrete_sequence=['#ef553b'])
        st.plotly_chart(fig_line, use_container_width=True)

with tab2:
    st.subheader("🕸️ Şirket Finansal Radar Analizi")
    st.write("Girdiğiniz değerlerin, sektör medyan değerlerine göre kıyaslanması.")
    
    # Radar Chart Verisi (Normalize edilmiş kıyaslama)
    categories = ['Kârlılık (A1)', 'Satış Gücü (A9)', 'Verimlilik (A24)', 'Sermaye (A3)', 'Solvabilite (A8)', 'Likidite (A46)']
    
    # Sektör Ortalamaları (İmputer'dan gelen medyanlar)
    medians = [median_values[0][feature_names.index(c.split('(')[1][:-1])] for c in categories]
    user_vals = [a1, a9, a24, a3, a8, a46]

    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(r=user_vals, theta=categories, fill='toself', name='Şirketiniz'))
    fig_radar.add_trace(go.Scatterpolar(r=medians, theta=categories, fill='toself', name='Sektör Ortalaması'))
    
    fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, max(user_vals+medians)*1.2])),
                          showlegend=True, height=500)
    st.plotly_chart(fig_radar, use_container_width=True)
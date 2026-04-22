import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from fpdf import FPDF
import io
import os

# 1. إعدادات الصفحة
st.set_page_config(page_title="Insurance AI Pro", layout="wide", page_icon="🩺")

# تحسين الـ CSS
st.markdown("""
<style>
    .status-bar {
        position: fixed;
        bottom: 0; left: 0; width: 100%;
        background: rgba(28, 31, 34, 0.95);
        color: #00ff9d; text-align: center;
        padding: 12px; font-size: 14px; z-index: 100;
        border-top: 2px solid #27ae60;
        backdrop-filter: blur(10px);
    }
</style>
""", unsafe_allow_html=True)

# 2. محرك التدريب (تعديل لتحميل البيانات من رابط خارجي لضمان التشغيل)
@st.cache_resource
def train_engine():
    try:
        # رابط مباشر لبيانات التأمين الصحي الشهيرة
        data_url = 'https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv'
        df = pd.read_csv(data_url)
        
        # هندسة الميزات (Feature Engineering)
        df['bmi_smoker'] = df['bmi'] * df['smoker'].map({'yes': 1, 'no': 0})
        X = df.drop('charges', axis=1)
        y = df['charges']
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        preprocessor = ColumnTransformer([
            ('num', StandardScaler(), ['age', 'bmi', 'children', 'bmi_smoker']),
            ('cat', OneHotEncoder(handle_unknown='ignore'), ['sex', 'smoker', 'region'])
        ])
        
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('regressor', RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))
        ])
        pipeline.fit(X_train, y_train)
        r2 = r2_score(y_test, pipeline.predict(X_test))
        return pipeline, r2
    except Exception as e:
        st.error(f"Failed to load data or train model: {e}")
        return None, 0.0

model, accuracy = train_engine()

# --- Sidebar ---
with st.sidebar:
    st.header("👤 Patient Profile")
    name = st.text_input("Full Name", "Guest User")
    age = st.slider("Age", 18, 100, 35)
    bmi = st.number_input("BMI", 10.0, 60.0, 27.0, step=0.1)
    children = st.selectbox("Children", [0,1,2,3,4,5])
    sex = st.radio("Gender", ["male", "female"], horizontal=True)
    smoker = st.radio("Smoker", ["no", "yes"], horizontal=True)
    region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])
    
    st.markdown("---")
    if bmi < 18.5: status, color = "Underweight", "#3498db"
    elif bmi < 25: status, color = "Healthy", "#2ecc71"
    elif bmi < 30: status, color = "Overweight", "#f1c40f"
    else: status, color = "Obese", "#e74c3c"
    st.markdown(f"<h2 style='color:{color}; text-align:center;'>{status}</h2>", unsafe_allow_html=True)

# --- Main Logic ---
if model:
    input_data = pd.DataFrame([{
        'age': age, 'bmi': bmi, 'children': children,
        'sex': sex, 'smoker': smoker, 'region': region,
        'bmi_smoker': bmi * (1 if smoker == 'yes' else 0)
    }])
    
    pred = model.predict(input_data)[0]
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("💰 Prediction")
        st.metric("Annual Cost", f"${pred:,.2f}")
        
    with col2:
        st.subheader("📊 Analysis")
        # حساب التوفير المحتمل
        improved_data = input_data.copy()
        improved_data['bmi'] = 24.0 if bmi > 24.9 else bmi
        improved_data['smoker'] = "no"
        improved_data['bmi_smoker'] = 0
        savings = max(0, pred - model.predict(improved_data)[0])
        st.metric("Potential Savings", f"${savings:,.2f}", delta_color="normal")

    # --- Factor Analysis Chart ---
    importances = model.named_steps['regressor'].feature_importances_
    features = model.named_steps['preprocessor'].get_feature_names_out()
    top_idx = np.argsort(importances)[-5:]
    
    fig, ax = plt.subplots()
    ax.barh([features[i].split('__')[-1] for i in top_idx], importances[top_idx], color='#27ae60')
    st.pyplot(fig)

    # --- PDF Export ---
    if st.button("📄 Download PDF Report"):
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", 'B', 16)
        pdf.cell(0, 10, "Insurance AI Analysis Report", ln=1, align='C')
        pdf.set_font("Arial", size=12)
        pdf.ln(10)
        pdf.cell(0, 10, f"Patient: {name}", ln=1)
        pdf.cell(0, 10, f"Predicted Annual Charges: ${pred:,.2f}", ln=1)
        pdf.cell(0, 10, f"Potential Annual Savings: ${savings:,.2f}", ln=1)
        
        buf = io.BytesIO()
        pdf_output = pdf.output(dest='S').encode('latin-1')
        st.download_button("Click to Download", data=pdf_output, file_name="Report.pdf")

# Status Bar
st.markdown(f'<div class="status-bar">🟢 System Online | Model Accuracy: {accuracy:.1%}</div>', unsafe_allow_html=True)
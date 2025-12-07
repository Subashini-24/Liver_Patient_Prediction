import streamlit as st
import numpy as np
import joblib

model = joblib.load('liver_model_smote.pkl')
scaler = joblib.load('scaler.pkl')

st.set_page_config(page_title="Liver Disease Predictor", page_icon="🩺", layout="centered")

st.markdown("""
<style>
body {
    background: linear-gradient(to right, #e0f7fa, #80deea);
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}
h1 {color: #004d40; text-align: center; font-size: 36px; font-weight:bold;}
h2 {text-align:center; font-size:28px;}
.stButton>button {
    background-color: #004d40;
    color: white;
    height: 45px;
    width: 170px;
    border-radius: 12px;
    font-size: 17px;
    font-weight: bold;
}
.input-box {
    background-color: #b2dfdb;
    padding: 12px;
    border-radius: 15px;
    margin-bottom: 12px;
    box-shadow: 3px 3px 10px rgba(0,0,0,0.2);
    transition: transform 0.2s;
}
.input-box:hover {
    transform: scale(1.02);
}
.icon {
    font-size:20px;
    margin-right:8px;
}
.pred-box {
    padding:15px;
    border-radius:15px;
    margin-top:15px;
    color:white;
    font-weight:bold;
    font-size:22px;
    text-align:center;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<h1>🩺 Liver Disease Prediction</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Predict liver disease using clinical features</p>", unsafe_allow_html=True)
st.markdown("---")
def input_box(icon, label, default, min_val=0, max_val=200, step=1, float_val=False):
    st.markdown('<div class="input-box">', unsafe_allow_html=True)
    st.markdown(f'<span class="icon">{icon}</span>', unsafe_allow_html=True)
    if float_val:
        val = st.number_input(label, min_value=float(min_val), max_value=float(max_val), value=float(default))
    else:
        val = st.number_input(label, min_value=int(min_val), max_value=int(max_val), value=int(default))
    st.markdown('</div>', unsafe_allow_html=True)
    return val

age = input_box("🎂", "Age", 30)
gender = st.selectbox("🧬 Gender", ["Male", "Female"])
total_bilirubin = input_box("💉", "Total Bilirubin", 1.0, float_val=True)
direct_bilirubin = input_box("💉", "Direct Bilirubin", 0.5, float_val=True)
alkaline_phosphotase = input_box("🧪", "Alkaline Phosphotase", 100)
alanine_aminotransferase = input_box("🧪", "Alamine Aminotransferase", 20)
aspartate_aminotransferase = input_box("🧪", "Aspartate Aminotransferase", 20)
total_proteins = input_box("🧬", "Total Proteins", 6.5, float_val=True)
albumin = input_box("🧬", "Albumin", 3.5, float_val=True)
albumin_globulin_ratio = input_box("⚖️", "Albumin/Globulin Ratio", 1.0, float_val=True)

if st.button("Predict"):
    gender_val = 1 if gender=="Male" else 0
    input_data = np.array([[age, gender_val, total_bilirubin, direct_bilirubin,
                            alkaline_phosphotase, alanine_aminotransferase,
                            aspartate_aminotransferase, total_proteins,
                            albumin, albumin_globulin_ratio]])
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][prediction]

    if prediction == 1:
        st.markdown(f'<div class="pred-box" style="background-color:#d32f2f;">Prediction: Liver Disease 🛑 | Confidence: {probability*100:.2f}%</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="pred-box" style="background-color:#388e3c;">Prediction: No Liver Disease ✅ | Confidence: {probability*100:.2f}%</div>', unsafe_allow_html=True)

st.markdown("---")
st.markdown("<p style='text-align:center;'>🔹 <b>Disclaimer:</b> For educational purposes only. Not a medical diagnosis.</p>", unsafe_allow_html=True)

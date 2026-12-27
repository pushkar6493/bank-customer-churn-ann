
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

# Page configuration
st.set_page_config(
    page_title="Bank Customer Churn Predictor",
    page_icon="🏦",
    layout="centered"
)

# Cache model and preprocessors so they load only once
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("churn_ann_model.keras")
    le = joblib.load("label_encoder.pkl")
    ct = joblib.load("column_transformer.pkl")
    sc = joblib.load("scaler.pkl")
    return model, le, ct, sc

model, le, ct, sc = load_artifacts()

# Header
st.title("🏦 Bank Customer Churn Predictor")
st.write(
    "Enter a customer's banking profile below to predict their churn probability "
    "using a class-weighted TensorFlow Artificial Neural Network."
)

# Sidebar for threshold tuning
st.sidebar.header("⚙️ Model Settings")
threshold = st.sidebar.slider(
    "Decision Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.65,
    step=0.05,
    help="Default is 0.65 (balances ~68% churn recall while cutting false alarms nearly in half)."
)
st.sidebar.caption(
    "• **0.50**: Aggressive (81% recall, higher false alarms)\n"
    "• **0.65**: Balanced (68% recall, 82.3% accuracy)\n"
    "• **0.70**: Conservative (65% recall, highest F1-score)"
)

# Customer input form
with st.form("churn_form"):
    st.subheader("Customer Details")
    col1, col2 = st.columns(2)

    with col1:
        geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.number_input("Age", min_value=18, max_value=100, value=40)
        tenure = st.slider("Tenure (Years with Bank)", min_value=0, max_value=10, value=3)
        credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=600)

    with col2:
        balance = st.number_input("Account Balance ($)", min_value=0.0, value=60000.0, step=1000.0)
        num_of_products = st.selectbox("Number of Bank Products", [1, 2, 3, 4], index=1)
        has_cr_card = st.selectbox("Has Credit Card?", ["Yes", "No"])
        is_active_member = st.selectbox("Is Active Member?", ["Yes", "No"])
        estimated_salary = st.number_input("Estimated Salary ($)", min_value=0.0, value=50000.0, step=1000.0)

    submitted = st.form_submit_button("Predict Churn Risk", use_container_width=True)

# Inference pipeline (matches exact column order used during training)
if submitted:
    input_df = pd.DataFrame({
        "CreditScore": [credit_score],
        "Geography": [geography],
        "Gender": le.transform([gender]),
        "Age": [age],
        "Tenure": [tenure],
        "Balance": [balance],
        "NumOfProducts": [num_of_products],
        "HasCrCard": [1 if has_cr_card == "Yes" else 0],
        "IsActiveMember": [1 if is_active_member == "Yes" else 0],
        "EstimatedSalary": [estimated_salary]
    })

    encoded_input = ct.transform(input_df)
    scaled_input = sc.transform(encoded_input)
    proba = float(model.predict(scaled_input, verbose=0)[0][0])

    st.divider()
    st.subheader("Prediction Result")
    st.metric(label="Churn Probability", value=f"{proba:.2%}")
    st.progress(min(max(proba, 0.0), 1.0))

    if proba >= threshold:
        st.error(
            f"⚠️ **High Risk of Churn** (Probability `{proba:.2%}` ≥ Threshold `{threshold:.0%}`)\n\n"
            "Recommended Action: Trigger retention outreach or loyalty offer."
        )
    else:
        st.success(
            f"✅ **Low Risk — Likely to Stay** (Probability `{proba:.2%}` < Threshold `{threshold:.0%}`)"
        )

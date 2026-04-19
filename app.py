
# ── CREDIT RISK STREAMLIT APP ──────────────────────────
import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ── Load Model & Scaler ──
import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = pickle.load(open(os.path.join(BASE_DIR, 'models', 'credit_risk_model.pkl'), 'rb'))
scaler = pickle.load(open(os.path.join(BASE_DIR, 'models', 'credit_risk_scaler.pkl'), 'rb'))

# ── Page Config ──
st.set_page_config(
    page_title="Credit Risk Assessor",
    page_icon="🏦",
    layout="centered"
)

# ── Title ──
st.title("🏦 Credit Risk Assessor")
st.markdown("Fill in the borrower details below to get an instant credit risk assessment.")
st.divider()

# ── Input Form ──
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    sex = st.selectbox("Sex", ["Male", "Female"])
    job = st.selectbox("Job Type", [0, 1, 2, 3],
                        help="0=Unskilled, 1=Unskilled resident, 2=Skilled, 3=Highly skilled")
    housing = st.selectbox("Housing", ["Own", "Rent", "Free"])
    saving_accounts = st.selectbox("Saving Accounts",
                                    ["Little", "Moderate", "Quite Rich", "Rich", "Unknown"])

with col2:
    checking_account = st.selectbox("Checking Account",
                                     ["Little", "Moderate", "Rich", "Unknown"])
    credit_amount = st.number_input("Credit Amount (€)",
                                     min_value=100, max_value=100000, value=5000)
    duration = st.number_input("Duration (months)",
                                min_value=1, max_value=120, value=24)
    purpose = st.selectbox("Purpose",
                            ["Car", "Furniture/Equipment", "Radio/TV",
                             "Domestic Appliances", "Repairs", "Education",
                             "Business", "Vacation/Others"])

st.divider()

# ── Encode Inputs ──
def encode_inputs(age, sex, job, housing, saving_accounts,
                   checking_account, credit_amount, duration, purpose):

    sex_map      = {"Male": 1, "Female": 0}
    housing_map  = {"Own": 2, "Rent": 1, "Free": 0}
    saving_map   = {"Little": 1, "Moderate": 2, "Quite Rich": 3, "Rich": 4, "Unknown": 0}
    checking_map = {"Little": 1, "Moderate": 2, "Rich": 3, "Unknown": 0}
    purpose_map  = {"Car": 0, "Furniture/Equipment": 1, "Radio/TV": 2,
                    "Domestic Appliances": 3, "Repairs": 4, "Education": 5,
                    "Business": 6, "Vacation/Others": 7}
    age_group    = 0 if age <= 25 else 1 if age <= 45 else 2

    input_df = pd.DataFrame({
        'Age':                [age],
        'Sex':                [sex_map[sex]],
        'Job':                [job],
        'Housing':            [housing_map[housing]],
        'Saving accounts':    [saving_map[saving_accounts]],
        'Checking account':   [checking_map[checking_account]],
        'Credit amount':      [credit_amount],
        'Duration':           [duration],
        'Purpose':            [purpose_map[purpose]],
        'Credit per Duration':[credit_amount / duration],
        'Age Group':          [age_group]
    })
    return input_df

# ── Predict Button ──
if st.button("🔍 Assess Credit Risk", use_container_width=True):

    # Encode & Scale
    input_df     = encode_inputs(age, sex, job, housing, saving_accounts,
                                  checking_account, credit_amount, duration, purpose)
    input_scaled = scaler.transform(input_df)

    # Predict
    probability  = model.predict_proba(input_scaled)[0][1]
    credit_score = round(100 - probability * 100, 1)

    # Risk Band
    if credit_score >= 70:
        risk_band = "Low Risk"
        emoji     = "🟢"
    elif credit_score >= 45:
        risk_band = "Medium Risk"
        emoji     = "🟡"
    else:
        risk_band = "High Risk"
        emoji     = "🔴"

    # ── Display Results ──
    st.divider()
    st.subheader("📊 Assessment Result")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Credit Score", f"{credit_score} / 100")
    with col2:
        st.metric("Bad Probability", f"{probability*100:.1f}%")
    with col3:
        st.metric("Risk Band", f"{emoji} {risk_band}")

    st.divider()
    if risk_band == "Low Risk":
        st.success("✅ LOW RISK — Recommended for loan approval!")
    elif risk_band == "Medium Risk":
        st.warning("⚠️ MEDIUM RISK — Review carefully before approving!")
    else:
        st.error("❌ HIGH RISK — Not recommended for loan approval!")
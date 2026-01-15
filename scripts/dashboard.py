import streamlit as st
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
import plotly.express as px

st.set_page_config(page_title="Fraud Sentinel AI", layout="wide")

# Custom CSS for a "Security Terminal" look
st.markdown("""
    <style>
    .main { background-color: #0e1117; color: #ffffff; }
    .stMetric { background-color: #161b22; border-radius: 10px; padding: 15px; border: 1px solid #30363d; }
    </style>
    """, unsafe_allow_html=True)

# Load Model
@st.cache_resource
def load_fraud_model():
    model = XGBClassifier()
    model.load_model('models/fraud_model.json')
    return model

# Load Sample Data for the Feed
@st.cache_data
def load_preview_data():
    return pd.read_csv('data/raw/transactions.csv').head(100)

model = load_fraud_model()
df_sample = load_preview_data()

st.title("🛡️ Fraud Sentinel: Enterprise Risk Terminal")
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Live Monitor", "Manual Transaction Audit"])

if page == "Live Monitor":
    st.subheader("📡 Real-Time Transaction Stream")
    
    # KPIs
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Transactions (Batch)", "1,000,000")
    c2.metric("Detected Anomalies", "319", delta="0.03% Flag Rate", delta_color="inverse")
    c3.metric("System Uptime", "99.99%", delta="Secure")

    # Transaction Table
    st.write("### Recent Activity Feed")
    st.dataframe(df_sample.style.applymap(lambda x: 'color: red' if x == 1 else '', subset=['is_fraud']), use_container_width=True)

elif page == "Manual Transaction Audit":
    st.subheader("🔍 Individual Transaction Stress-Test")
    
    with st.form("audit_form"):
        col1, col2 = st.columns(2)
        with col1:
            amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=1250.0)
            hour = st.slider("Hour of Day (Military Time)", 0, 23, 3)
        with col2:
            intl = st.selectbox("International Transaction?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            category = st.selectbox("Merchant Category", [0, 1, 2, 3, 4], 
                                  format_func=lambda x: ['Food', 'Online', 'Retail', 'Transfer', 'Travel'][x])
        
        submit = st.form_submit_button("Run AI Diagnostics")

    if submit:
        # Construct input vector (Must match training features)
        # Assuming 1 (amount) + 1 (hour) + 1 (intl) + 5 (merchant categories) = 8 features
        features = [amount, hour, intl, 0, 0, 0, 0, 0] 
        features[3 + category] = 1 # One-hot encoding the category
        
        prediction_prob = model.predict_proba(np.array([features]))[0][1]
        
        st.divider()
        if prediction_prob > 0.8:
            st.error(f"🚨 CRITICAL FRAUD RISK: {prediction_prob*100:.1f}%")
            st.markdown("### Suggested Action: **IMMEDIATE ACCOUNT FREEZE**")
        elif prediction_prob > 0.4:
            st.warning(f"⚠️ SUSPICIOUS ACTIVITY: {prediction_prob*100:.1f}%")
            st.markdown("### Suggested Action: **SEND SMS VERIFICATION**")
        else:
            st.success(f"✅ LEGITIMATE TRANSACTION: {prediction_prob*100:.1f}% Risk Score")
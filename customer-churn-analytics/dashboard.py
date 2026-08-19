"""Streamlit dashboard for Customer Churn Analytics and Prediction.

Provides KPI cards, interactive data exploration, and a real-time churn risk
simulator utilizing Logistic Regression and Random Forest models.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data_cleaning import clean_data, load_raw_data
from src.machine_learning import preprocess_data

# Page config
st.set_page_config(
    page_title="Customer Churn & Retention Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        border: 1px solid #e9ecef;
        text-align: center;
    }
    .metric-label {
        font-size: 14px;
        color: #6c757d;
        font-weight: 500;
        margin-bottom: 5px;
    }
    .metric-value {
        font-size: 26px;
        font-weight: 700;
        color: #212529;
    }
    .metric-sub {
        font-size: 12px;
        color: #2e7d32;
        margin-top: 5px;
    }
    .metric-sub-red {
        font-size: 12px;
        color: #c62828;
        margin-top: 5px;
    }
    </style>
    """,
    unsafe_allowed_html=True,
)


@st.cache_data
def load_and_cache_data():
    """Load and clean dataset for dashboard visualization."""
    raw = load_raw_data()
    clean, report = clean_data(raw)
    return raw, clean, report


@st.cache_resource
def load_trained_models(df: pd.DataFrame):
    """Train machine learning models and fit scaler on dashboard startup."""
    X, y, feature_names = preprocess_data(df)

    # Scale numeric columns
    scaler = StandardScaler()
    numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    X_scaled = X.copy()
    X_scaled[numeric_cols] = scaler.fit_transform(X_scaled[numeric_cols])

    # Fit Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_scaled, y)

    # Fit Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_scaled, y)

    return lr, rf, scaler, feature_names, X_scaled, y


# Load datasets & models
raw_df, clean_df, quality_report = load_and_cache_data()
lr_model, rf_model, scaler, feature_names, X_scaled, y_train = load_trained_models(clean_df)

# Sidebar
st.sidebar.image("https://img.icons8.com/color/96/000000/dashboard.png", width=80)
st.sidebar.title("Retention Dashboard")
st.sidebar.markdown(
    "Interactive metrics, data exploration, and risk simulator for telecom customer churn."
)
st.sidebar.markdown("---")
st.sidebar.markdown("### Quick Navigation")
nav = st.sidebar.radio(
    "Go To:",
    ["KPIs & Overview", "Interactive Explorer", "Real-Time Churn Simulator"],
)

st.sidebar.markdown("---")
st.sidebar.markdown("📊 **IBM Telco Dataset**  \n7,043 customers × 21 variables")

# Header
st.title("Customer Churn & Predictive Intelligence Dashboard")
st.markdown("Quantifying customer attrition and predicting risk with Scikit-learn.")
st.markdown("---")

# Navigation Routing
if nav == "KPIs & Overview":
    # Metrics Row
    total_cust = len(clean_df)
    churn_count = clean_df["Churn"].eq("Yes").sum()
    churn_rate = churn_count / total_cust
    total_rev = clean_df["MonthlyCharges"].sum()
    churn_rev = clean_df.loc[clean_df["Churn"].eq("Yes"), "MonthlyCharges"].sum()
    churn_rev_share = churn_rev / total_rev

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">TOTAL CUSTOMERS</div>
                <div class="metric-value">{total_cust:,}</div>
                <div class="metric-sub">Active Customer Base</div>
            </div>
            """,
            unsafe_allowed_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">CHURN RATE</div>
                <div class="metric-value">{churn_rate:.2%}</div>
                <div class="metric-sub-red">{churn_count:,} Customers Lost</div>
            </div>
            """,
            unsafe_allowed_html=True,
        )

    with col3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">MONTHLY REVENUE</div>
                <div class="metric-value">${total_rev:,.0f}</div>
                <div class="metric-sub">Total Recurring Charges</div>
            </div>
            """,
            unsafe_allowed_html=True,
        )

    with col4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">REVENUE EXPOSURE</div>
                <div class="metric-value">${churn_rev:,.0f}</div>
                <div class="metric-sub-red">{churn_rev_share:.1%} of Monthly Base</div>
            </div>
            """,
            unsafe_allowed_html=True,
        )

    st.markdown("### Base Distribution & Contracts")
    c1, c2 = st.columns(2)

    with c1:
        # Donut Chart for overall churn
        counts = clean_df["Churn"].value_counts().reset_index()
        counts.columns = ["Churn Status", "Customers"]
        fig = px.pie(
            counts,
            names="Churn Status",
            values="Customers",
            hole=0.4,
            color="Churn Status",
            color_discrete_map={"No": "#2e7d32", "Yes": "#c62828"},
            title="Overall Customer Retention",
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        # Churn by contract
        contract_churn = (
            clean_df.groupby("Contract")["Churn"]
            .apply(lambda s: s.eq("Yes").mean() * 100)
            .reset_index()
        )
        contract_churn.columns = ["Contract Type", "Churn Rate (%)"]
        fig = px.bar(
            contract_churn,
            x="Contract Type",
            y="Churn Rate (%)",
            color="Contract Type",
            color_discrete_sequence=["#1565c0", "#6a1b9a", "#00838f"],
            title="Churn Rate by Contract Type",
            text=contract_churn["Churn Rate (%)"].round(1),
        )
        st.plotly_chart(fig, use_container_width=True)

elif nav == "Interactive Explorer":
    st.markdown("### Interactive Data Exploration")
    st.markdown("Filter and drill down into customer demographics and service choices.")

    # Filters
    f_cols = st.columns(3)
    with f_cols[0]:
        sel_contract = st.selectbox("Contract Type", ["All"] + list(clean_df["Contract"].unique()))
    with f_cols[1]:
        sel_internet = st.selectbox(
            "Internet Service", ["All"] + list(clean_df["InternetService"].unique())
        )
    with f_cols[2]:
        sel_payment = st.selectbox(
            "Payment Method", ["All"] + list(clean_df["PaymentMethod"].unique())
        )

    # Filter dataframe
    filtered = clean_df.copy()
    if sel_contract != "All":
        filtered = filtered[filtered["Contract"] == sel_contract]
    if sel_internet != "All":
        filtered = filtered[filtered["InternetService"] == sel_internet]
    if sel_payment != "All":
        filtered = filtered[filtered["PaymentMethod"] == sel_payment]

    st.markdown(f"**Filtered Cohort Size:** {len(filtered):,} customers")

    # Visualizations
    tab1, tab2 = st.tabs(["Charges vs. Churn", "Tenure vs. Churn"])

    with tab1:
        fig = px.box(
            filtered,
            x="Churn",
            y="MonthlyCharges",
            color="Churn",
            color_discrete_map={"No": "#2e7d32", "Yes": "#c62828"},
            labels={"MonthlyCharges": "Monthly Charges (USD)"},
            title="Monthly Charges Distribution by Churn Status",
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        fig = px.histogram(
            filtered,
            x="tenure",
            color="Churn",
            barmode="overlay",
            color_discrete_map={"No": "#2e7d32", "Yes": "#c62828"},
            labels={"tenure": "Tenure (months)"},
            title="Tenure Distribution by Churn Status",
        )
        st.plotly_chart(fig, use_container_width=True)

elif nav == "Real-Time Churn Simulator":
    st.markdown("### Real-Time Customer Churn Risk Simulator")
    st.markdown("Adjust customer attributes below to predict churn probability in real time.")

    c1, c2 = st.columns([1, 1])

    with c1:
        st.markdown("#### Customer Attributes")
        sim_gender = st.selectbox("Gender", ["Female", "Male"])
        sim_senior = st.selectbox("Senior Citizen?", ["No", "Yes"])
        sim_partner = st.selectbox("Has Partner?", ["No", "Yes"])
        sim_dependents = st.selectbox("Has Dependents?", ["No", "Yes"])
        sim_tenure = st.slider("Customer Tenure (months)", 0, 72, 12)
        sim_phone = st.selectbox("Has Phone Service?", ["Yes", "No"])

        # Multiple lines dropdown conditional on phone service
        if sim_phone == "Yes":
            sim_multilines = st.selectbox("Multiple Lines?", ["No", "Yes"])
        else:
            sim_multilines = "No phone service"

        sim_internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])

        # Security options conditional on internet
        if sim_internet != "No":
            sim_security = st.selectbox("Online Security?", ["No", "Yes"])
            sim_backup = st.selectbox("Online Backup?", ["No", "Yes"])
            sim_device = st.selectbox("Device Protection?", ["No", "Yes"])
            sim_support = st.selectbox("Tech Support?", ["No", "Yes"])
            sim_tv = st.selectbox("Streaming TV?", ["No", "Yes"])
            sim_movies = st.selectbox("Streaming Movies?", ["No", "Yes"])
        else:
            sim_security = "No internet service"
            sim_backup = "No internet service"
            sim_device = "No internet service"
            sim_support = "No internet service"
            sim_tv = "No internet service"
            sim_movies = "No internet service"

        sim_contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        sim_paperless = st.selectbox("Paperless Billing?", ["Yes", "No"])
        sim_payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

        sim_monthly = st.slider("Monthly Charges ($)", 18.0, 120.0, 70.0)
        sim_total = st.number_input(
            "Total Charges ($)", min_value=0.0, max_value=9000.0, value=sim_monthly * sim_tenure
        )

    with c2:
        st.markdown("#### Prediction & Risk Analysis")

        # Assemble user input dictionary
        user_input = {
            "gender": sim_gender,
            "SeniorCitizen": sim_senior,
            "Partner": sim_partner,
            "Dependents": sim_dependents,
            "tenure": sim_tenure,
            "PhoneService": sim_phone,
            "MultipleLines": sim_multilines,
            "InternetService": sim_internet,
            "OnlineSecurity": sim_security,
            "OnlineBackup": sim_backup,
            "DeviceProtection": sim_device,
            "TechSupport": sim_support,
            "StreamingTV": sim_tv,
            "StreamingMovies": sim_movies,
            "Contract": sim_contract,
            "PaperlessBilling": sim_paperless,
            "PaymentMethod": sim_payment,
            "MonthlyCharges": sim_monthly,
            "TotalCharges": sim_total,
        }

        # Convert to single row dataframe
        df_user = pd.DataFrame([user_input])

        # Preprocess binary maps
        binary_cols = [
            "gender",
            "SeniorCitizen",
            "Partner",
            "Dependents",
            "PhoneService",
            "PaperlessBilling",
        ]
        for col in binary_cols:
            if col in df_user.columns:
                if col == "gender":
                    df_user[col] = df_user[col].map({"Female": 1, "Male": 0})
                else:
                    df_user[col] = df_user[col].map({"Yes": 1, "No": 0})

        # Preprocess multi-class dummy variables
        cat_cols = [
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "Contract",
            "PaymentMethod",
        ]
        df_user_encoded = pd.get_dummies(df_user, columns=cat_cols, dtype=int)

        # Re-align dummy columns exactly with feature_names
        for col in feature_names:
            if col not in df_user_encoded.columns:
                df_user_encoded[col] = 0
        df_user_encoded = df_user_encoded[feature_names]

        # Scale numeric features
        numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
        df_user_encoded[numeric_cols] = scaler.transform(df_user_encoded[numeric_cols])

        # Run model inference
        lr_prob = lr_model.predict_proba(df_user_encoded)[0, 1]
        rf_prob = rf_model.predict_proba(df_user_encoded)[0, 1]

        # Display Probabilities
        st.markdown("##### Churn Probabilities")
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.metric("Logistic Regression", f"{lr_prob:.1%}")
        with col_m2:
            st.metric("Random Forest", f"{rf_prob:.1%}")

        # Risk Classification
        avg_prob = (lr_prob + rf_prob) / 2
        if avg_prob >= 0.6:
            risk_label = "HIGH RISK"
            risk_color = "red"
            risk_desc = "The customer is highly likely to churn. Proactive engagement required."
        elif avg_prob >= 0.3:
            risk_label = "MEDIUM RISK"
            risk_color = "orange"
            risk_desc = (
                "The customer shows moderate indicators of attrition. Monitor closely."
            )
        else:
            risk_label = "LOW RISK"
            risk_color = "green"
            risk_desc = "The customer shows high loyalty and stable metrics."

        # Risk Alert Banner
        st.markdown(
            f"""
            <div style="background-color: {risk_color}; padding: 15px; border-radius: 8px; text-align: center; margin-bottom: 20px;">
                <span style="color: white; font-size: 20px; font-weight: bold;">{risk_label} ({avg_prob:.1%})</span>
            </div>
            """,
            unsafe_allowed_html=True,
        )
        st.write(risk_desc)

        # Risk Factor Explanations (derived from Logistic Regression coefficients)
        st.markdown("##### Major Risk / Protective Drivers for this Customer")

        # Compute log-odds contributions
        coefs = lr_model.coef_[0]
        contributions = df_user_encoded.values[0] * coefs

        drivers_df = pd.DataFrame(
            {"Feature": feature_names, "Log-Odds Contribution": contributions}
        )
        drivers_df = drivers_df[drivers_df["Log-Odds Contribution"] != 0].copy()

        # Split risk vs protective
        risks = (
            drivers_df[drivers_df["Log-Odds Contribution"] > 0]
            .sort_values(by="Log-Odds Contribution", ascending=False)
            .head(3)
        )
        protects = (
            drivers_df[drivers_df["Log-Odds Contribution"] < 0]
            .sort_values(by="Log-Odds Contribution")
            .head(3)
        )

        st.markdown("**Top Churn Risk Drivers (Increase Risk):**")
        if not risks.empty:
            for _, r in risks.iterrows():
                st.markdown(f"- ⚠️ **{r['Feature']}** (Contribution: +{r['Log-Odds Contribution']:.2f})")
        else:
            st.markdown("- None")

        st.markdown("**Top Retention Drivers (Decrease Risk):**")
        if not protects.empty:
            for _, p in protects.iterrows():
                st.markdown(f"- ✅ **{p['Feature']}** (Contribution: {p['Log-Odds Contribution']:.2f})")
        else:
            st.markdown("- None")

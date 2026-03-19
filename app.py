import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# ==========================================
# 1. RFMTC CLASSIFICATION PIPELINE
# ==========================================

def run_blood_pipeline(df):
    df_ml = df.copy()
    
    # Map Target: 2 (Donated) -> 1, 1 (Not Donated) -> 0
    df_ml['Class'] = df_ml['Class'].map({2: 1, 1: 0})
    
    # Feature Selection (V1: Recency, V2: Frequency, V3: Monetary, V4: Time)
    features = ['V1', 'V2', 'V3', 'V4']
    X = df_ml[features]
    y = df_ml['Class']

    # Split and Scale
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Random Forest Classifier
    model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Evaluation
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    
    return model, features, acc, df_ml, y_test, y_pred

# ==========================================
# 2. STREAMLIT DASHBOARD UI
# ==========================================

st.set_page_config(page_title="LifeStream Analytics", layout="wide")

st.title("🩸 LifeStream: Blood Donation RFMTC Analysis")
st.markdown("Predicting donor behavior using Recency, Frequency, Monetary, and Time metrics.")

try:
    # Load Dataset
    df = pd.read_csv('blood_transfusion_data.csv')
    
    # Process
    model, feature_list, accuracy, df_processed, y_test, y_pred = run_blood_pipeline(df)

    # --- TOP METRICS ---
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Donors", len(df))
    m2.metric("Avg Recency (Months)", f"{df['V1'].mean():.1f}")
    m3.metric("Model Accuracy", f"{accuracy:.2%}")
    m4.metric("Active Donors (Target)", df_processed['Class'].sum())

    st.divider()

    # --- STATISTICAL ANALYSIS (SEABORN) ---
    st.subheader("📊 Donor Profiling & Correlation")
    col1, col2 = st.columns(2)

    with col1:
        st.write("**RFMTC Correlation Heatmap**")
        fig_heat, ax_heat = plt.subplots()
        sns.heatmap(df_processed[['V1', 'V2', 'V3', 'V4', 'Class']].corr(), annot=True, cmap='Reds', ax=ax_heat)
        st.pyplot(fig_heat)

    with col2:
        st.write("**Donation Frequency vs. Class**")
        fig_box, ax_box = plt.subplots()
        sns.boxplot(data=df_processed, x='Class', y='V2', palette='Reds', ax=ax_box)
        ax_box.set_xticklabels(['Not Donated', 'Donated'])
        st.pyplot(fig_box)

    st.divider()

    # --- INTERACTIVE INSIGHTS (PLOTLY) ---
    st.subheader("🌐 Interactive Donor Behavior")
    col3, col4 = st.columns(2)

    with col3:
        # Visualizing Recency vs. Frequency colored by Donation Class
        fig_scat = px.scatter(
            df_processed, x='V1', y='V4', color='Class',
            labels={'V1': 'Recency (Months)', 'V4': 'Time Since First Donation'},
            title="Recency vs. Total Relationship Time",
            color_continuous_scale=['#ffcccc', '#cc0000']
        )
        st.plotly_chart(fig_scat, use_container_width=True)

    with col4:
        # Importance of variables
        importances = model.feature_importances_
        feat_df = pd.DataFrame({'Feature': feature_list, 'Importance': importances}).sort_values('Importance')
        fig_bar = px.bar(feat_df, x='Importance', y='Feature', orientation='h', title="Top Predictors of Donation")
        st.plotly_chart(fig_bar, use_container_width=True)

    # --- CONFUSION MATRIX ---
    st.divider()
    st.subheader("🎯 Model Performance: Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig_cm, ax_cm = plt.subplots(figsize=(5, 3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    st.pyplot(fig_cm)

except FileNotFoundError:
    st.error("Error: 'blood_transfusion_data.csv' not found.")
except Exception as e:
    st.error(f"Error: {e}")
# 🩸 LifeStream: Blood Donation Forecasting

## 📌 Project Overview

Based on the Hsin-Chu City Blood Transfusion Center dataset, this project implements a modified **RFMTC marketing model** (Recency, Frequency, Monetary, Time, and Class). The goal is to classify whether a donor will donate blood in a target period based on their historical behavior.

## 📊 Feature Breakdown

- **V1 (Recency)**: Months since the last donation.
- **V2 (Frequency)**: Total number of donations.
- **V3 (Monetary)**: Total blood donated in c.c.
- **V4 (Time)**: Months since the first donation.
- **Class (Target)**: Binary classification of donation status.

## 🛠️ Usage

1. Place `blood_transfusion_data.csv` in the root folder.
2. Install requirements: `pip install -r requirements.txt`.
3. Run the app: `streamlit run app.py`.

## 🧠 Model

A **Random Forest Classifier** is used to handle the non-linear relationship between a donor's length of stay (Time) and their recent activity (Recency).
# LifeStream-Blood-Donation-Predictive-Analytics

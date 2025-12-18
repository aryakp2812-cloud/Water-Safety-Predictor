# 💧 Water Potability Predictor (Streamlit App)

## Overview
This project predicts whether water is **safe (1)** or **unsafe (0)** based on chemical and physical water quality parameters.  
It uses a trained **Support Vector Classifier (SVC)** model with **class weighting** and **SMOTE** to handle class imbalance.

---

## Features
- Input water quality parameters via Streamlit interface
- Handles missing values and outliers
- Feature scaling using RobustScaler
- Real-time prediction using trained SVC model
- Safety-focused prediction (penalizes false negatives)
- Confusion matrix visualization

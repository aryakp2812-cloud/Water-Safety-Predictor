
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import pickle

CURRENT_DIR = os.path.dirname('D:\Data_Science\Git\Project_1\Project_2\app.py')

# --- Configuration & File Paths ---
MODEL_PATH = "D:/Data_Science/Git/Project_1/Project_2/final_svc_model.pkl"
SCALER_PATH = "D:/Data_Science/Git/Project_1/Project_2/robust_scaler.pkl"
FEATURES_PATH ="D:/Data_Science/Git/Project_1/Project_2/feature_names.json"

# --- Asset Loading Function (Cached for performance) ---

# @st.cache_resource ensures the model and scaler are only loaded once, 
# which is crucial for application performance.
@st.cache_resource
def load_assets():
    """Loads the model, scaler, and feature names."""
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        # Load feature names list (ensures input order is correct)
        with open (FEATURES_PATH,'r') as f:
            loaded_dict = json.load(f)
            feature_names = list(loaded_dict.values())
        return model, scaler, feature_names
    except FileNotFoundError as e:
        st.error(f"Required file not found: {e}. Please ensure the necessary files (.pkl, .json) are in the same directory and that 'train_and_save.py' was run successfully.")
        return None, None, None

model, scaler, feature_names = load_assets()


# --- Streamlit UI Setup ---
st.set_page_config(
    page_title="Water Safety Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---- Working Background Image for New Streamlit ----
background_image_url = "https://images.pexels.com/photos/416528/pexels-photo-416528.jpeg?cs=srgb&dl=pexels-pixabay-416528.jpg&fm=jpg"

st.markdown(
    f"""
    <style>
    
    /* Set water background */
    .stAppViewContainer {{
        background: url("{background_image_url}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
    }}

    /* Make headings readable */
    h1, h2, h3 {{
        color: #ffffff !important;
        text-shadow: 2px 2px 6px #000000;
        font-weight: 900;
    }}

    /* Normal text, labels */
    p, label, span {{
        color: #ffffff !important;
        text-shadow: 1px 1px 4px black;
        font-weight: 600;
    }}

    /* Input boxes readable */
    .stTextInput input, .stNumberInput input {{
        background-color: rgba(255,255,255,0.7) !important;
        color: black !important;
        font-weight: 600;
    }}
    </style>
    """,
    unsafe_allow_html=True
)

st.title("💧 Water Safety Predictor")
st.markdown("Enter the water quality parameters below to instantly predict if the water is **Safe (1)** or **Unsafe (0)** for consumption.")
st.markdown("---")

# --- Input Form ---
if model and scaler and feature_names:
    st.subheader("Input Parameters (All values are required)")
    
    # Define default values for a balanced starting point, 
    # based on general knowledge or sample means from the dataset

    input_data = {}
    
    # Use 3 columns for a clean, responsive layout
    cols = st.columns(3) 

    # Loop through features to create input fields
    for i, feature in enumerate(feature_names):
        with cols[i % 3]: 
            display_label = feature.replace('_',' ').title()
            input_data[feature] = st.number_input(
                # Title case the feature name and replace underscores for better readability
                label = display_label,
                min_value=0.0,
                value=None,
                step=0.001,
                format="%g",
                key=feature
            )

    st.markdown("---")

    # --- Prediction Logic ---
    if st.button("🔬 Analyze Water Sample", type="primary"):
        # 1. Prepare data for model: Create a DataFrame ensuring column order is correct
        input_df = pd.DataFrame([input_data], columns=feature_names)

        # 2. Scale the input data using the loaded RobustScaler
        scaled_input = scaler.transform(input_df)

        # 3. Make the prediction
        prediction = model.predict(scaled_input)[0]

        # 4. Display the result
        st.subheader("Prediction Outcome:")
        
        if prediction == 1.0:
            st.success("✅ Prediction: SAFE for Consumption (Class 1)")
            st.markdown("💧 The water is predicted to be potable. The model has classified this sample as low risk.")
        else:
            st.error("🛑 Prediction: UNSAFE for Consumption (Class 0)")
            st.warning("⚠️ **CRITICAL RISK DETECTED.** This sample is predicted to be **UNSAFE**")
            
# --- Sidebar for Context ---
with st.sidebar:
    st.header("Model Details")
    st.info(
        """
        **Classification Model:** SVC (Support Vector Classifier)
        
        **Tuning Strategy (Safety Focused):**
        * **Imbalance Handling:** SMOTE Over-sampling was used on the training data.
        * **Safety Tuning:** **Class Weighting** ({Unsafe: 2, Safe: 1}) was applied to the SVC to severely penalize **False Negatives** (misclassifying Unsafe water as Safe). This makes the model extremely cautious.
        * **Feature Scaling:** RobustScaler was applied to all inputs.
        """
    )

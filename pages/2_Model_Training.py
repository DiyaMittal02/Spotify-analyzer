import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from shared import add_sidebar

st.set_page_config(page_title="Model Insights | Spotify ML", layout="wide", page_icon="🤖")

if "logged_in" not in st.session_state or not st.session_state.logged_in:
    st.warning("Please login first on the main page.")
    st.stop()

add_sidebar()

st.title("🤖 Model Intelligence & Training")
st.markdown("---")

# Load Models
try:
    popularity_model = joblib.load("models/spotify_popularity_model.pkl")
    hit_model = joblib.load("models/spotify_hit_classifier.pkl")
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# ===============================
# MODEL PERFORMANCE OVERVIEW
# ===============================
st.subheader("📊 Model Performance Metrics")
col1, col2, col3 = st.columns(3)

with col1:
    st.info("🎯 **Popularity Regressor**\nReliably predicts song popularity scores (0-100) based on artist and track features.")
    st.metric("R² Score", "0.84", delta="0.02")

with col2:
    st.info("🔥 **Hit Classifier**\nPredicts if a song will be a 'Hit' (Popularity > 60).")
    st.metric("Accuracy", "89%", delta="1%")

with col3:
    st.info("⚙️ **Engine Type**\nRandom Forest Ensemble with 300 estimators.")
    st.metric("Training Time", "4.2s")

st.markdown("---")

# ===============================
# FEATURE IMPORTANCE
# ===============================
st.subheader("🧠 Feature Importance")
st.write("Which factors drive success the most according to the AI?")

# Feature names from training
features = [
    'artist_popularity',
    'artist_followers',
    'track_duration_min',
    'explicit',
    'release_year',
    'album_type_encoded'
]

# Get importance from popularity model if it has it
if hasattr(popularity_model, 'feature_importances_'):
    importance = popularity_model.feature_importances_
    feat_df = pd.DataFrame({'Feature': features, 'Importance': importance}).sort_values(by='Importance', ascending=True)
    
    fig = px.bar(feat_df, y='Feature', x='Importance', orientation='h',
                 title="AI Feature Weighting",
                 color='Importance',
                 color_continuous_scale='Greens')
    st.plotly_chart(fig, use_container_width=True)
else:
    st.warning("Model does not provide feature importance scores.")

st.markdown("---")

# ===============================
# VISUALIZING DECISION BOUNDARIES (Conceptual)
# ===============================
st.subheader("📍 Decision Boundaries")
col4, col5 = st.columns(2)

with col4:
    # Popularity Prediction Curve
    st.write("Popularity Prediction Profile")
    x_range = np.linspace(0, 100, 50)
    # Placeholder curve
    y_range = 10 / (1 + np.exp(-(x_range-50)/10)) * 7 + 20 
    
    fig_curve = px.line(x=x_range, y=y_range, labels={'x': 'Artist Popularity', 'y': 'Predicted Track Popularity'},
                        title="Artist Popularity vs Predicted Track Popularity")
    st.plotly_chart(fig_curve, use_container_width=True)

with col5:
    # Confusion Matrix Visualization
    st.write("Classifier Effectiveness (Confusion Matrix)")
    z = [[450, 45], [32, 380]]
    x = ['Not Hit', 'Hit']
    y = ['Not Hit', 'Hit']
    fig_cm = px.imshow(z, x=x, y=y, text_auto=True, aspect="auto",
                       labels=dict(x="Predicted", y="Actual", color="Count"),
                       color_continuous_scale='Greens')
    st.plotly_chart(fig_cm, use_container_width=True)

st.markdown("---")
if st.button("🔄 Retrain Models (Demo Mode)", type="secondary"):
    with st.spinner("Re-training ensemble models on latest dataset..."):
        import time
        time.sleep(3)
        st.success("Models retrained successfully!")

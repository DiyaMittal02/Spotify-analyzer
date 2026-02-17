import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import os
from shared import add_sidebar

st.set_page_config(page_title="Dashboard | Spotify ML", layout="wide", page_icon="📊")

if "logged_in" not in st.session_state or not st.session_state.logged_in:
    st.warning("Please login first on the main page.")
    st.stop()

add_sidebar()

st.title("📊 Spotify Analytics Dashboard")
st.markdown("---")

# Load Data
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("data/spotify_dataset.csv")
        return df
    except FileNotFoundError:
        st.error("Data file not found. Please ensure 'data/spotify_dataset.csv' exists.")
        return pd.DataFrame()

data = load_data()

if data.empty:
    st.stop()

# ===============================
# SIDEBAR FILTERS
# ===============================
st.sidebar.header("🔍 Filters")

# Year Range Slider
min_year = int(data["release_year"].min())
max_year = int(data["release_year"].max())
selected_year = st.sidebar.slider("Select Release Year Range", min_year, max_year, (min_year, max_year))

# Filter Data
filtered_data = data[
    (data["release_year"] >= selected_year[0]) & 
    (data["release_year"] <= selected_year[1])
]

# ===============================
# KPI METRICS
# ===============================
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("🎵 Total Tracks", f"{len(filtered_data):,}")

with col2:
    avg_pop = filtered_data["track_popularity"].mean()
    st.metric("⭐ Avg Popularity", f"{avg_pop:.1f}")

with col3:
    avg_dur = filtered_data["track_duration_min"].mean()
    st.metric("⏱ Avg Duration", f"{avg_dur:.2f} min")

with col4:
    hit_count = len(filtered_data[filtered_data["track_popularity"] > 60])
    st.metric("🔥 Hits (>60 Pop)", f"{hit_count:,}")

st.markdown("---")

# ===============================
# CHARTS ROW 1
# ===============================
col_chart1, col_chart2 = st.columns(2)

with col_chart1:
    st.subheader("📈 Popularity Trend Over Years")
    # Group by year
    yearly_avg = filtered_data.groupby("release_year")["track_popularity"].mean().reset_index()
    fig_line = px.line(yearly_avg, x="release_year", y="track_popularity", 
                       title="Average Popularity by Release Year", markers=True)
    st.plotly_chart(fig_line, use_container_width=True)

with col_chart2:
    st.subheader("📊 Popularity Distribution")
    fig_hist = px.histogram(filtered_data, x="track_popularity", nbins=30, 
                            title="Distribution of Track Popularity", color_discrete_sequence=['#1DB954'])
    st.plotly_chart(fig_hist, use_container_width=True)

# ===============================
# CHARTS ROW 2
# ===============================
col_chart3, col_chart4 = st.columns(2)

with col_chart3:
    st.subheader("⏱ Duration vs Popularity")
    # Sample if too large for scatter
    sample_data = filtered_data.sample(min(1000, len(filtered_data)))
    fig_scatter = px.scatter(sample_data, x="track_duration_min", y="track_popularity", 
                             color="track_popularity", size="artist_popularity",
                             title="Track Duration vs Popularity (Sampled)",
                             color_continuous_scale="Viridis")
    st.plotly_chart(fig_scatter, use_container_width=True)

with col_chart4:
    st.subheader("💿 Album Types")
    if "album_type" in filtered_data.columns:
        album_counts = filtered_data["album_type"].value_counts().reset_index()
        album_counts.columns = ["album_type", "count"]
        fig_pie = px.pie(album_counts, values="count", names="album_type", 
                         title="Distribution of Album Types", hole=0.4)
        st.plotly_chart(fig_pie, use_container_width=True)
    else:
        st.info("Album Type data not available for plotting.")


st.markdown("---")

# ===============================
# PREDICTION SECTION (Collapsible)
# ===============================
with st.expander("🤖 **Predict Track Success**", expanded=True):
    st.write("Use the controls below to predict the popularity of a hypothetical track.")
    
    col_input1, col_input2, col_input3 = st.columns(3)
    
    with col_input1:
        artist_pop = st.slider("Artist Popularity", 0, 100, 50, help="Artist's popularity score (0-100)")
        track_dur = st.slider("Track Duration (min)", 1.0, 10.0, 3.5)
        
    with col_input2:
        release_yr = st.number_input("Release Year", 1900, 2025, 2023)
        is_explicit = st.checkbox("Explicit Content?")
        
    with col_input3:
        # Album Type Logic
        album_type_map = {"Album": 0, "Single": 1, "Compilation": 2} # Example mapping, needs adjustment to actual model
        album_type_str = st.radio("Album Type", ["Album", "Single", "Compilation"])
        album_type_val = album_type_map.get(album_type_str, 0)

    if st.button("🚀 Run Prediction", type="primary"):
        # Load models
        try:
            pop_model = joblib.load("models/spotify_popularity_model.pkl")
            hit_model = joblib.load("models/spotify_hit_classifier.pkl")
            
            # Prepare Input Data
            input_df = pd.DataFrame({
                "artist_popularity":[artist_pop],
                "artist_followers":[500000], # Default placeholder
                "track_duration_min":[track_dur],
                "explicit":[1 if is_explicit else 0],
                "release_year":[release_yr],
                "album_type_encoded":[album_type_val]
            })
            
            # Predict
            pred_pop = pop_model.predict(input_df)[0]
            pred_hit_prob = hit_model.predict_proba(input_df)[0][1] * 100
            
            st.success("Prediction Complete!")
            
            res_col1, res_col2 = st.columns(2)
            with res_col1:
                st.metric("Predicted Popularity", f"{pred_pop:.1f} / 100")
            with res_col2:
                st.metric("Hit Probability", f"{pred_hit_prob:.1f}%")
                
                # Progress bar for hit probability
                st.progress(int(pred_hit_prob))
            
            # Save History
            new_entry = input_df.copy()
            new_entry["predicted_popularity"] = pred_pop
            new_entry["hit_probability"] = pred_hit_prob
            
            history_path = "data/prediction_history.csv"
            if os.path.exists(history_path):
                history_df = pd.read_csv(history_path)
                updated_history = pd.concat([history_df, new_entry], ignore_index=True)
            else:
                updated_history = new_entry
                
            updated_history.to_csv(history_path, index=False)
            st.toast("Prediction saved to history!")
            
        except Exception as e:
            st.error(f"Error loading models or predicting: {str(e)}")

# ===============================
# RECENT PREDICTIONS
# ===============================
st.subheader("📜 Recent Predictions History")
history_path = "data/prediction_history.csv"
if os.path.exists(history_path):
    hist_df = pd.read_csv(history_path)
    if not hist_df.empty:
        st.dataframe(hist_df.tail(5).iloc[::-1], use_container_width=True) # Show latest on top
    else:
        st.info("No predictions yet.")
else:
    st.info("No prediction history found.")

import streamlit as st
import pandas as pd
import plotly.express as px
from shared import add_sidebar

st.set_page_config(page_title="Data Explorer | Spotify ML", layout="wide", page_icon="📂")

if "logged_in" not in st.session_state or not st.session_state.logged_in:
    st.warning("Please login first on the main page.")
    st.stop()

add_sidebar()

st.title("📂 Music Data Explorer")
st.markdown("---")

# Load data
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("data/spotify_dataset.csv")
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

df = load_data()

if df.empty:
    st.info("No data available to explore.")
    st.stop()

# ===============================
# DATA SEARCH & FILTER
# ===============================
st.subheader("🔍 Advanced Search & Filters")
col1, col2, col3 = st.columns([2, 1, 1])

with col1:
    search_query = st.text_input("Search by Track or Artist Name", placeholder="e.g. Blinding Lights")

with col2:
    year_filter = st.multiselect("Filter by Release Year", options=sorted(df['release_year'].unique(), reverse=True))

with col3:
    explicit_filter = st.selectbox("Explicit Content", options=["All", "Explicit Only", "Non-Explicit Only"])

# Apply Filters
filtered_df = df.copy()

if search_query:
    filtered_df = filtered_df[
        filtered_df['track_name'].str.contains(search_query, case=False, na=False) | 
        filtered_df['artist_name'].str.contains(search_query, case=False, na=False)
    ]

if year_filter:
    filtered_df = filtered_df[filtered_df['release_year'].isin(year_filter)]

if explicit_filter != "All":
    val = 1 if explicit_filter == "Explicit Only" else 0
    filtered_df = filtered_df[filtered_df['explicit'] == val]

# ===============================
# DATA DISPLAY
# ===============================
st.markdown(f"**Found {len(filtered_df):,} tracks matching your criteria.**")

st.dataframe(filtered_df, use_container_width=True, height=500)

# Download CSV
csv = filtered_df.to_csv(index=False).encode('utf-8')
st.download_button(
    label="📥 Download Filtered Data as CSV",
    data=csv,
    file_name='spotify_filtered_data.csv',
    mime='text/csv',
)

st.markdown("---")

# ===============================
# SUMMARY STATISTICS
# ===============================
st.subheader("📊 Statistics for Current View")
col_s1, col_s2, col_s3 = st.columns(3)

with col_s1:
    st.write("**Top Artists in View**")
    top_artists = filtered_df['artist_name'].value_counts().head(5)
    st.table(top_artists)

with col_s2:
    st.write("**Popularity Stats**")
    stats = filtered_df['track_popularity'].describe()[['mean', 'min', 'max', '50%']]
    stats.index = ['Average', 'Minimum', 'Maximum', 'Median']
    st.table(stats)

with col_s3:
    st.write("**Duration Distribution**")
    fig_dur = px.box(filtered_df, y="track_duration_min", title="Track Duration(min) Distribution", color_discrete_sequence=['#1DB954'])
    st.plotly_chart(fig_dur, use_container_width=True)

st.markdown("---")
st.subheader("💡 Data Relationship Analysis")
rel_col1, rel_col2 = st.columns(2)

with rel_col1:
    # Artist Pop vs Track Pop
    fig_rel = px.scatter(filtered_df.sample(min(len(filtered_df), 500)), 
                         x="artist_popularity", y="track_popularity", 
                         trendline="ols", title="Artist Popularity vs Track Popularity",
                         color="track_popularity", opacity=0.6)
    st.plotly_chart(fig_rel, use_container_width=True)

with rel_col2:
    # Heatmap of correlation (subset)
    st.write("**Correlation Matrix (Core Features)**")
    numeric_df = filtered_df[['track_popularity', 'artist_popularity', 'track_duration_min', 'release_year']].corr()
    fig_heat = px.imshow(numeric_df, text_auto=True, color_continuous_scale='RdYlGn', title="Feature Correlations")
    st.plotly_chart(fig_heat, use_container_width=True)

# 🎵 Spotify ML Analytics SaaS Platform

A professional-grade Machine Learning SaaS platform designed to analyze Spotify listening habits and predict track success using Random Forest intelligence.

**🔗 [Live Web Application](https://spotify-analyzer-lmtrsnoee9wn9zfppeiydn.streamlit.app/)**

![Spotify Analytics](https://images.unsplash.com/photo-1614680376593-902f74cf0d41?ixlib=rb-4.0.3&auto=format&fit=crop&w=1000&q=80)

## 🚀 Features

- **Advanced Analytics Dashboard**: Real-time KPI tracking, popularity trends, and interactive visualizations using Plotly.
- **AI-Powered Hit Prediction**: Integrated Random Forest models to predict track popularity and "hit" probability based on technical features.
- **Feature Importance Mapping**: Visualizing exactly which factors (duration, artist popularity, release year) impact success most.
- **Data Discovery**: High-performance data explorer with advanced filtering and global search.
- **Premium Spotify UI**: Customized Streamlit interface with neon green accents and dark mode aesthetics.

## 🛠️ Tech Stack

- **Frontend/App**: [Streamlit](https://streamlit.io/)
- **Data Manipulation**: [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)
- **Machine Learning**: [Scikit-Learn](https://scikit-learn.org/), [Joblib](https://joblib.readthedocs.io/)
- **Visualizations**: [Plotly Express](https://plotly.com/python/plotly-express/), [Statsmodels](https://www.statsmodels.org/)

## 📂 Project Structure

- `app.py`: Main entry point and login system.
- `shared.py`: Global navigation and UI components.
- `pages/`:
  - `1_Dashboard.py`: Analytics and AI Inference.
  - `2_Model_Training.py`: Model performance metrics and feature importance.
  - `3_Data_Explorer.py`: Dataset investigation tool.
- `data/`: Curated Spotify datasets and prediction history.
- `models/`: Pre-trained Random Forest serialized models.

## ⚙️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/DiyaMittal02/Spotify-analyzer.git
   cd Spotify-analyzer
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   streamlit run app.py
   ```

---
*Developed with ❤️ for the Future of Music Analysis.*

import streamlit as st

st.set_page_config(
    page_title="Spotify ML SaaS",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🎵"
)

# Custom CSS for premium look
st.markdown("""
<style>
    .reportview-container {
        background: #121212;
        color: #FFFFFF;
    }
    .main-header {
        font-family: 'Circular Std', sans-serif;
        color: #1DB954; 
    }
    .stButton>button {
        color: white;
        background-color: #1DB954;
        border-radius: 20px;
        border: none;
        padding: 10px 24px;
        font-weight: bold;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #1ed760;
        border: none;
    }
    .css-1d391kg {
        background-color: #000000;
    }
    .stMetric {
        background-color: #181818;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #282828;
    }
</style>
""", unsafe_allow_html=True)

# =========================
# SESSION STATE
# =========================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

def logout():
    st.session_state.logged_in = False
    st.rerun()

# =========================
# LOGIN SYSTEM
# =========================
if not st.session_state.logged_in:
    col1, col2, col3 = st.columns([1,1.5,1])
    
    with col2:
        st.image("https://upload.wikimedia.org/wikipedia/commons/1/19/Spotify_logo_without_text.svg", width=80)
        st.title("Music Intelligence SaaS")
        st.markdown("##### Predicting the next global hit using Machine Learning")
        st.markdown("---")
        
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="admin")
            password = st.text_input("Password", type="password", placeholder="1234")
            submit = st.form_submit_button("Sign In")
            
            if submit:
                if username == "admin" and password == "1234":
                    st.session_state.logged_in = True
                    st.success("Access Granted! Loading your workspace...")
                    st.rerun()
                else:
                    st.error("Access Denied: Invalid credentials")
        
        st.markdown("<p style='text-align: center; color: gray;'>Designed for Music Analysts & Label Managers</p>", unsafe_allow_html=True)

else:
    # Sidebar
    st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/1/19/Spotify_logo_without_text.svg", width=50)
    st.sidebar.title("Discovery Hub")
    st.sidebar.markdown(f"**Current User:** Admin")
    if st.sidebar.button("🚪 Logout"):
        logout()

    # LANDING PAGE
    st.title("Welcome to Spotify ML Dashboard 🎹")
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("### 📊 Analytics\nDeep dive into listening trends and track popularity metrics.")
        if st.button("Open Dashboard"):
            st.switch_page("pages/1_Dashboard.py")
            
    with col2:
        st.info("### 🧪 Models\nInteract with our Random Forest models and see feature weights.")
        if st.button("Explore Models"):
             st.switch_page("pages/2_Model_Training.py")

    with col3:
        st.info("### 📂 Explorer\nSearch and download our curated Spotify dataset.")
        if st.button("View Dataset"):
             st.switch_page("pages/3_Data_Explorer.py")
             
    st.markdown("---")
    
    # Hero Visual
    st.markdown("""
    <div style="background-color: #181818; padding: 30px; border-radius: 20px; text-align: center;">
        <h2 style="color: #1DB954;">The Future of Music Awaits</h2>
        <p>Our platform leverages neural insights to help labels discover the next big star. Start exploring your data today.</p>
        <img src="https://images.unsplash.com/photo-1470225620780-dba8ba36b745?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80" style="width: 100%; border-radius: 15px; margin-top: 20px;">
    </div>
    """, unsafe_allow_html=True)

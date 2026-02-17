import streamlit as st

def add_sidebar():
    # CSS to hide the default sidebar navigation and style our custom one
    st.markdown("""
        <style>
            [data-testid="stSidebarNav"] {
                display: none;
            }
            .stSidebar {
                background-color: #000000;
            }
            .stSidebar [data-testid="stMarkdownContainer"] p {
                font-family: 'Circular Std', sans-serif;
                font-weight: 600;
            }
        </style>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.image("https://upload.wikimedia.org/wikipedia/commons/1/19/Spotify_logo_without_text.svg", width=60)
        st.title("Discovery Hub")
        st.markdown("---")
        
        st.page_link("app.py", label="🏠 Home")
        st.page_link("pages/1_Dashboard.py", label="📊 Analytics Dashboard")
        st.page_link("pages/2_Model_Training.py", label="🤖 AI Model Insights")
        st.page_link("pages/3_Data_Explorer.py", label="📂 Music Explorer")
        
        st.markdown("---")
        
        # User Profile Mini-Card
        st.markdown("""
            <div style="background-color: #181818; padding: 10px; border-radius: 10px; margin-bottom: 20px;">
                <p style="margin: 0; color: #1DB954; font-size: 0.8em;">LOGGED IN AS</p>
                <p style="margin: 0; font-weight: bold;">System Admin</p>
            </div>
        """, unsafe_allow_html=True)
        
        if st.button("🚪 Sign Out", use_container_width=True):
            st.session_state.logged_in = False
            st.switch_page("app.py")

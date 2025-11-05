"""
Combined Streamlit application for the Stack Overflow dashboards.

This entry point merges the one‑year (2025 Global Landscape) and multi‑year
(2020–2025 Trends) dashboards into a single Streamlit app with tabs.  Each
dashboard lives in its own module (`one_year_dashboard_duckdb.py` and
`multi_year_dashboard_duckdb.py`) and provides a `render_*` function that
draws the UI when called.  This top‑level script sets the page
configuration and provides a simple tab selector to switch between the
dashboards.

To run locally:

    streamlit run streamlit_app.py

Before running, ensure that the `.streamlit/secrets.toml` file contains
your Supabase credentials (URL and anon/service key) as described in the
other modules.  See the README or code comments for details.
"""

import streamlit as st

import one_year_dashboard as one_year
import multi_year_dashboard as multi_year


def main() -> None:
    """Top‑level entry point for the combined dashboards."""
    # Set the page configuration once.  This must be done before any
    # Streamlit UI is created.
    st.set_page_config(page_title="Stack Overflow Dashboards", layout="wide")

    # Make fonts bigger + style custom tabs
    st.markdown(
        """
        <style>
        /* Remove column padding for seamless tabs */
        div[data-testid="column"] { padding: 0 !important; }
        
        /* Base button style */
        div.stButton > button {
            width: 100%;
            border-radius: 8px 8px 0 0;
            border: 2px solid rgba(0,0,0,0.1);
            border-bottom: 3px solid transparent;
            padding: 0.8rem 1.5rem;
            font-size: 2.0rem;
            font-weight: 500;
            background: rgba(240, 242, 246, 0.5);
            color: rgba(49, 51, 63, 0.6);
            transition: all 0.2s ease;
            margin: 0 0.25rem;
        }
        div.stButton > button:hover {
            background: rgba(255, 255, 255, 0.9);
            color: rgba(49, 51, 63, 0.9);
            border-bottom-color: #884DFF;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Initialise choice
    if "choice" not in st.session_state:
        st.session_state["choice"] = "One-Year"

    # Top navigation
    nav_col1, nav_col2, nav_spacer = st.columns([1.2, 1.2, 7])

    with nav_col1:
        if st.session_state["choice"] == "One-Year":
            st.markdown("""
                <div style='background: white; border: 2px solid #884DFF; border-bottom: 3px solid #884DFF; 
                            border-radius: 8px 8px 0 0; padding: 0.8rem 1.5rem; text-align: center; 
                            font-size: 1.1rem; font-weight: 600; color: #884DFF; margin: 0 0.25rem;'>
                     One-Year Dashboard
                </div>
            """, unsafe_allow_html=True)
        else:
            if st.button("One-Year Dashboard", key="btn_one", use_container_width=True):
                st.session_state["choice"] = "One-Year"
                st.rerun()

    with nav_col2:
        if st.session_state["choice"] == "Multi-Year":
            st.markdown("""
                <div style='background: white; border: 2px solid #884DFF; border-bottom: 3px solid #884DFF; 
                            border-radius: 8px 8px 0 0; padding: 0.8rem 1.5rem; text-align: center; 
                            font-size: 1.1rem; font-weight: 600; color: #884DFF; margin: 0 0.25rem;'>
                     Multi-Year Trends
                </div>
            """, unsafe_allow_html=True)
        else:
            if st.button("Multi-Year Trends", key="btn_multi", use_container_width=True):
                st.session_state["choice"] = "Multi-Year"
                st.rerun()

    st.markdown("<div style='border-bottom: 2px solid rgba(0,0,0,0.1); margin-bottom: 1.5rem;'></div>",
                unsafe_allow_html=True)

    # Render dashboard
    choice = st.session_state["choice"]
    if choice == "One-Year":
        one_year.render_one_year()
    elif choice == "Multi-Year":
        multi_year.render_multi_year()


if __name__ == "__main__":
    main()

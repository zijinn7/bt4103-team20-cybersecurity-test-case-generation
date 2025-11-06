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

    # Styles: same font size for both tabs, fixed width, clear highlight for active
    st.markdown(
        """
        <style>
        /* Remove column padding for seamless tab bar */
        div[data-testid="column"] { padding: 0 !important; }

        /* Inactive tab (button styled as text with border) */
        div.stButton > button {
            background: transparent !important;
            border: 0px solid #E5E7EB !important;
            border-bottom: 3px solid transparent !important;
            border-radius: 10px 10px 0 0 !important;
            padding: 0.6rem 1rem !important;
            font-size: 2.0rem !important;     /* unified size */
            font-weight: 500 !important;
            
            box-shadow: none !important;
            margin: 0 0.25rem !important;
            width: 500px !important;          /* fixed, wide */
            text-align: center !important;
        }
        /* Ensure inner label matches size (Streamlit may wrap text inside span/p) */
        div.stButton > button p,
        div.stButton > button span,
        div.stButton > button div {
            font-size: 2.0rem !important;     /* unified size */
            line-height: 1.2 !important;
        }
        div.stButton > button:hover {
            background: rgba(255,255,255,0.6) !important;
            color: #5B21B6 !important;
            text-decoration: underline;
        }

        /* Active tab (static element) */
        .active-tab {
            display: inline-block;
            padding: 0.6rem 1rem;
            font-size: 2.0rem;                /* same size as inactive */
            font-weight: 700;                  /* bold when active */
            color: #5B21B6;
            background: #F5F3FF;               /* light highlight */
            border: 0px solid #C4B5FD;
            border-bottom: 4px solid #7C3AED;
            border-radius: 10px 10px 0 0;
            margin: 0 0.25rem;
            width: 500px;                      /* fixed, wide */
            text-align: center;
            box-shadow: 0 2px 6px rgba(124, 58, 237, 0.08);
        }

        /* Separator under tab bar */
        .tabbar-separator {
            border-bottom: 2px solid rgba(0,0,0,0.08);
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Initialise choice
    if "choice" not in st.session_state:
        st.session_state["choice"] = "One-Year"

    # --- Tab-like navigation (text with borders) ---
    nav_col1, nav_col2, nav_spacer = st.columns([3, 3, 5])

    with nav_col1:
        if st.session_state["choice"] == "One-Year":
            st.markdown(
                "<div class='active-tab'>2025 Global Landscape</div>", unsafe_allow_html=True)
        else:
            if st.button("2025 Global Landscape", key="btn_one", use_container_width=False):
                st.session_state["choice"] = "One-Year"
                st.rerun()

    with nav_col2:
        if st.session_state["choice"] == "Multi-Year":
            st.markdown(
                "<div class='active-tab'>Multi-Year Trends</div>", unsafe_allow_html=True)
        else:
            if st.button("Multi-Year Trends", key="btn_multi", use_container_width=False):
                st.session_state["choice"] = "Multi-Year"
                st.rerun()

    st.markdown("<div class='tabbar-separator'></div>", unsafe_allow_html=True)

    # Render dashboard
    choice = st.session_state["choice"]
    if choice == "One-Year":
        one_year.render_one_year()
    elif choice == "Multi-Year":
        multi_year.render_multi_year()


if __name__ == "__main__":
    main()

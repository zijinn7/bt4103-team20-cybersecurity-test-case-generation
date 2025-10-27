"""
Multi‑Year (2020-2025) Dashboard – Stack Overflow Developer Survey
----------------------------------------------------------

This Streamlit application implements the “Multi-Year Trends” dashboard
for the Stack Overflow Developer Survey using a local DuckDB database. The
interface follows the layout and filtering behaviour described in your
design document: a left sidebar provides high‑level filters (country and
education level) and each chart offers its own additional controls. The
dashboard comprises six visualisations:

1. **Job Role Trends** – a line chart showing % share of (major) DevTypes
   with a salary range slider. 
2. **Skills Worked With Over Time** – a line chart showing usage % across
   the years, filtered by type of skills. 
3. **Skills Desired Over Timee** – a line chart showing desired % across
   the years, filtered by type of skills.
4. **Median Salary Trend Over Time** – a compact box‑and‑whisker style
   summary for selected roles with a salary range slider.
5. **Job Satisfaction Over Time** – a heatmap showing average/median 
   satisfaction by role/year.
6. **Learning Methods Trends** - a pie chart showing most common learning 
   resources by role. 

The application loads the raw survey CSV into DuckDB on first run.  It
standardises a handful of country names and converts compensation,
experience and satisfaction fields to numeric types.  All job role names are
preserved exactly as reported.  DuckDB is used as the local database,
but most computations are performed in pandas for simplicity.  When you
eventually connect to an online database, you can replace the data
loading function with a BigQuery or Snowflake reader without altering
the chart logic.

Usage:
    streamlit run multi_year_dashboard_duckdb.py

Dependencies:
    streamlit, pandas, numpy, duckdb, altair

Notes:
    • The CSV path can be changed via the `CSV_PATH` constant.  Ensure the
      file is present before running the app.
    • The placeholder chart for skills can be replaced with your
      implementation once you decide on the visualisation type.
"""

import os
from typing import List, Tuple

import duckdb
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt


# todo: connect to supabase 


def apply_global_filters(
    df: pd.DataFrame,
    selected_countries: List[str],
    selected_ed_levels: List[str],
    selected_roles: List[str]
) -> pd.DataFrame:
    """Return a new DataFrame filtered by country, education level, and role

    If a filter list is empty, that criterion is ignored (i.e., all values
    are retained for that column).  The original DataFrame is not modified.

    Args:
        df: The survey responses DataFrame.
        selected_countries: List of countries chosen by the user.
        selected_ed_levels: List of education levels chosen by the user.
        selected_roles: List of roles chosen by the user.

    Returns:
        A filtered copy of the DataFrame.
    """
    filtered = df.copy()
    if selected_countries:
        filtered = filtered[filtered['country'].isin(selected_countries)]
    if selected_ed_levels:
        filtered = filtered[filtered['ed_level'].isin(selected_ed_levels)]
    if selected_roles:
        filtered = filtered[filtered['role'].isin(selected_roles)]
    return filtered


def main() -> None:
    """Entry point for the Streamlit dashboard (Multi-Year Trends)."""
    st.set_page_config(page_title="Multi-Year Trends", layout="wide")

    st.markdown("""
        <style>
        .sticky-right { position: sticky; top: 1rem; }
        </style>
        """, unsafe_allow_html=True)

    # todo: load df
    # ------------------------ load data ------------------------

    st.markdown("""
        <style>
        [data-testid="stSidebar"] {
            background: transparent !important;
            padding: 0 !important;
            margin: 0 !important;
        }
        [data-testid="stSidebar"] > div:first-child {
            background: var(--secondary-background-color);
            border-radius: 16px;
            border: 5px solid rgba(0,0,0,0.08);
            margin: 7rem 0.5rem 1.5rem 0.5rem;
            padding: 1.2rem 1rem 1.2rem 1rem;
            box-shadow: 0 2px 8px rgba(0,0,0,0.04);
            height: calc(50vh);
        }
        </style>
    """, unsafe_allow_html=True)

    st.sidebar.header("Global Filters")
    st.markdown("""
        <style>
        [data-testid="stSidebar"] {
            background: transparent !important;
            padding: 0 !important;
            margin: 0 !important;
        }
        [data-testid="stSidebar"] > div:first-child {
            background: var(--secondary-background-color);
            border-radius: 16px;
            border: 5px solid rgba(0,0,0,0.08);
            margin: 7rem 0.5rem 1.5rem 0.5rem;
            padding: 1.2rem 1rem 1.2rem 1rem;
            box-shadow: 0 2px 8px rgba(0,0,0,0.04);
            height: calc(50vh);
        }
        </style>
    """, unsafe_allow_html=True)

    st.sidebar.header("Global Filters")
    # country_options = sorted(df['country'].dropna().unique())
    # ed_options = sorted(df['ed_level'].dropna().unique())
    # role_options = sorted(df['role'].dropna().unique())
    # temporary mock data for layout testing
    country_options = ["Singapore", "United States", "India", "Germany"]
    ed_options = [
        "Primary School", "Secondary School", "Bachelor's degree",
        "Master's degree", "Doctorate"
    ]
    role_options = [
        "Developer, front-end", "Developer, back-end", "Data Analyst",
        "Data Engineer", "Product Manager"
    ]
    selected_countries = st.sidebar.multiselect(
        "Country", options=country_options, default=[])
    selected_ed_levels = st.sidebar.multiselect(
        "Education Level", options=ed_options, default=[])
    selected_roles = st.sidebar.multiselect(
        "Job Role", options=role_options, default=[])

    # uncomment later
    # filtered_df = apply_global_filters(
    #     df, selected_countries, selected_ed_levels, selected_roles)
    # st.caption(f"**Responses after filtering:** {len(filtered_df):,}")
    # selected_countries = st.sidebar.multiselect(
    #     "Country", options=country_options, default=[])
    # selected_ed_levels = st.sidebar.multiselect(
    #     "Education Level", options=ed_options, default=[])
    # selected_roles = st.sidebar.multiselect(
    #     "Job Role", options=role_options, default=[])

    # filtered_df = apply_global_filters(
    #     df, selected_countries, selected_ed_levels, selected_roles)
    # st.caption(f"**Responses after filtering:** {len(filtered_df):,}")

    # ------------------------ 2-column layout ------------------------
    # Left col two rows (1 tile + 2 tiles); right col three rows
    left, right = st.columns([2, 1], gap="large")

    # === LEFT — Row 1: Job Role Trends (wide) === 
    with left:
        # sticky container via CSS (optional)
        st.markdown("""
            <style>
            .sticky-right { position: sticky; top: 1rem; }
            </style>
            """, unsafe_allow_html=True)
        # native bordered container (the card)
        with st.container(border=True):
            st.markdown('<div class="tile">', unsafe_allow_html=True)
            st.subheader("Job Role Trends")
            st.info(
                "This section will show trends in job roles from 2020 to 2025. "
                "Final chart will use years on the x-axis and counts on the y-axis, "
                "with color legend by role. "
            )
            st.markdown('</div>', unsafe_allow_html=True)

        # === LEFT — Row 2: (A) Skills Worked With  (B) Skills Desired ===
        c1, c2 = st.columns(2, gap="large")

        with c1:
            st.markdown("""
                <style>
                .sticky-right { position: sticky; top: 1rem; }
                </style>
                """, unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown('<div class="tile">', unsafe_allow_html=True)
                sub_col, filter_col = st.columns([2, 1])
                with sub_col:
                    st.subheader("Skills Worked With")
                with filter_col:
                    skills_type = st.selectbox("Skill Type", ['Language', 'Database', 'Web Framework', 'Cloud Platform', 'Dev Environment'],
                            index=0, key="skills_worked_type", label_visibility="collapsed")
                st.info(
                    "This section will show trends in skills worked with from 2020 to 2025. "
                    "Final chart will use years on the x-axis and counts on the y-axis, "
                    "with color legend by skill. "
                )

        with c2:
            st.markdown("""
                <style>
                .sticky-right { position: sticky; top: 1rem; }
                </style>
                """, unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown('<div class="tile">', unsafe_allow_html=True)
                sub_col, filter_col = st.columns([2, 1])
                with sub_col:
                    st.subheader("Skills Desired")
                with filter_col:
                    skills_type = st.selectbox("Skill Type", ['Language', 'Database', 'Web Framework', 'Cloud Platform', 'Dev Environment'],
                            index=0, key="skills_desired_type", label_visibility="collapsed")
                st.info(
                    "This section will show trends in skills desired from 2020 to 2025. "
                    "Final chart will use years on the x-axis and counts on the y-axis, "
                    "with color legend by skill. "
                )
                st.markdown('</div>', unsafe_allow_html=True)

    # === RIGHT — (A) Median Salary  (B) Job Satisfaction  (C) Learning Methods ===
    with right:
        st.markdown("""
            <style>
            .sticky-right { position: sticky; top: 1rem; }
            </style>
            """, unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="tile">', unsafe_allow_html=True)
            st.subheader("Median Salary Trend")
            st.info(
                "This will render yearly salary distributions for selected roles. "
                "Final chart will use years on the x-axis and salary on the y-axis. "
            )
            st.markdown('</div>', unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown('<div class="tile">', unsafe_allow_html=True)
            st.subheader("Job Satisfaction Over Time")
            st.info(
                "This will render a heatmap of satisfaction by role x year"
                "Final chart will use years on the x-axis and role on the y-axis, "
            )
            st.markdown('</div>', unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown('<div class="tile">', unsafe_allow_html=True)
            st.subheader("Learning Methods Used")
            st.info(
                "This will render a pie chart of learning methods"
            )
            st.markdown('</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()

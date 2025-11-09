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
    streamlit run multi_year_dashboard.py

Dependencies:
    streamlit, pandas, numpy, altair

Notes:
    • The CSV path can be changed via the `CSV_PATH` constant.  Ensure the
      file is present before running the app.
    • The placeholder chart for skills can be replaced with your
      implementation once you decide on the visualisation type.
"""

import os
from typing import List, Tuple

from supabase import create_client  # Supabase client for remote data
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

# ---------------------------------------------------------------------------
# Supabase integration
# ---------------------------------------------------------------------------

# Only fetch columns actually needed by the dashboard.
REQUIRED_COLUMNS = [
    "id",
    "year",
    "country",
    "ed_level",
    "role",
    "comp",
    "work_exp",
    "job_sat",
    # skills worked with
    "language_have", "database_have", "platform_have", "webframe_have",
    # skills desired
    "language_want", "database_want", "platform_want", "webframe_want",
    "learn_code"
]


@st.cache_data(show_spinner=False)
def load_responses_supabase(max_rows: int | None = None) -> pd.DataFrame:
    """
    Load the multi‑year survey data from Supabase.

    Strategy:
      1. Attempt keyset pagination only if 'id' looks numeric.
      2. Otherwise use offset pagination with projected columns.
      3. Auto‑detect server hard limit (often 1000) and adapt batch size.
    """
    url = None
    key = None
    try:
        url = st.secrets["supabase"]["url"]
        key = st.secrets["supabase"]["key"]
    except Exception:
        url = os.environ.get("SUPABASE_URL")
        key = os.environ.get("SUPABASE_ANON_KEY")
    if not url or not key:
        st.error(
            "Supabase credentials are not configured. Set secrets or environment variables.")
        return pd.DataFrame()

    client = create_client(url, key)
    table_name = "stackoverflow_data_cleaned_multi_year_exploded_new"
    requested_batch_size = int(os.environ.get("SUPABASE_PAGE_SIZE", "2000"))
    cols = ",".join(REQUIRED_COLUMNS)

    # First probe: get a small sample to infer id characteristics.
    try:
        probe = client.table(table_name).select(
            "id").order("id").limit(5).execute()
    except Exception as exc:
        st.error(f"Probe query failed: {exc}")
        return pd.DataFrame()
    if getattr(probe, "error", None):
        st.error(f"Probe error: {probe.error}")
        return pd.DataFrame()

    sample_ids = [r["id"] for r in (probe.data or []) if "id" in r]

    def is_numeric(x):
        try:
            int(x)
            return True
        except Exception:
            return False
    numeric_id = all(is_numeric(v) for v in sample_ids) and len(sample_ids) > 0

    all_records: list[dict] = []
    batch_size = requested_batch_size
    # Supabase/PostgREST may cap at 1000; we detect if we always get exactly 1000 when requesting >1000.
    hard_cap_detected = False

    try:
        if numeric_id:
            # Keyset pagination
            last_id = None
            while True:
                q = (
                    client.table(table_name)
                    .select(cols)
                    .order("id")
                    .limit(batch_size)
                )
                if last_id is not None:
                    q = q.gt("id", last_id)
                resp = q.execute()
                if getattr(resp, "error", None):
                    st.error(f"Error querying Supabase: {resp.error}")
                    return pd.DataFrame()
                batch = resp.data or []
                if not batch:
                    break
                all_records.extend(batch)
                last_id = batch[-1]["id"]  # use last in ordered batch
                # Detect cap
                if len(batch) == 1000 and batch_size > 1000 and not hard_cap_detected:
                    batch_size = 1000
                    hard_cap_detected = True
                if len(batch) < batch_size:
                    break
                if max_rows and len(all_records) >= max_rows:
                    break
        else:
            # Offset pagination
            start = 0
            while True:
                end = start + batch_size - 1
                resp = (
                    client.table(table_name)
                    .select(cols)
                    .order("id")
                    .range(start, end)
                    .execute()
                )
                if getattr(resp, "error", None):
                    st.error(f"Error querying Supabase: {resp.error}")
                    return pd.DataFrame()
                batch = resp.data or []
                if not batch:
                    break
                all_records.extend(batch)
                # Detect cap
                if len(batch) == 1000 and batch_size > 1000 and not hard_cap_detected:
                    batch_size = 1000
                    hard_cap_detected = True
                if len(batch) < batch_size:
                    break
                start += batch_size
                if max_rows and len(all_records) >= max_rows:
                    break
    except Exception as exc:
        st.error(f"Exception while fetching data from Supabase: {exc}")
        return pd.DataFrame()

    if max_rows and len(all_records) > max_rows:
        all_records = all_records[:max_rows]

    df = pd.DataFrame(all_records)

    for col in ["comp", "work_exp", "job_sat", "year", "id"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            
    return df

# ---------------------------------------------------------------------------
# Global filters
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# Helper functions 
# ---------------------------------------------------------------------------

def compute_compensation_stats(
    df: pd.DataFrame,
    salary_range: Tuple[float, float],
    year_col: str = "year",
) -> pd.DataFrame:
    """
    Compute compensation and experience statistics grouped by year.

    Assumes `df` has already been globally filtered (incl. job role).
    Roles are NOT re-filtered here.

    Returns columns:
        year, avg_work_exp, min_comp, q1_comp, median_comp,
        mean_comp, q3_comp, max_comp, count
    """
    # keep only rows with comp
    comp_df = df.dropna(subset=["comp"]).copy()

    # salary range filter
    comp_df = comp_df[
        (comp_df["comp"] >= salary_range[0]) &
        (comp_df["comp"] <= salary_range[1])
    ]

    if comp_df.empty:
        return pd.DataFrame()

    grouped = comp_df.groupby(year_col)

    stats = grouped.agg(
        avg_work_exp=("work_exp", "mean"),
        min_comp=("comp", "min"),
        q1_comp=("comp", lambda x: x.quantile(0.25)),
        median_comp=("comp", "median"),
        mean_comp=("comp", "mean"),
        q3_comp=("comp", lambda x: x.quantile(0.75)),
        max_comp=("comp", "max"),
        count=("comp", "count"),
    ).reset_index()

    numeric_cols = [
        "avg_work_exp", "min_comp", "q1_comp",
        "median_comp", "mean_comp", "q3_comp", "max_comp"
    ]
    stats[numeric_cols] = stats[numeric_cols].apply(
        lambda col: col.astype(float))

    return stats

def compute_role_counts(
    df: pd.DataFrame,
    salary_range: tuple[float, float],
    year_col: str = "year",
    role_col: str = "role",
) -> pd.DataFrame:
    """
    Count number of responses per (year, role) after salary filter.
    Assumes df is already filtered by the global role filter.
    """
    # keep year + role
    df = df.dropna(subset=[year_col, role_col]).copy()

    # salary filter
    df = df[
        (df["comp"].notna()) &
        (df["comp"] >= salary_range[0]) &
        (df["comp"] <= salary_range[1])
    ]

    if df.empty:
        return pd.DataFrame(columns=[year_col, role_col, "count"])

    role_counts = (
        df.groupby([year_col, role_col])
          .size()
          .reset_index(name="count")
    )

    return role_counts

def compute_job_satisfaction(
    df: pd.DataFrame,
    salary_range: tuple[float, float],
    year_col: str = "year",
    role_col: str = "role",
    sat_col: str = "job_sat",
) -> pd.DataFrame:
    """
    Aggregate job satisfaction at (year, role) level.
    Uses mean satisfaction for the heatmap.
    """
    # need year, role, satisfaction
    sat_df = df.dropna(subset=[year_col, role_col, sat_col]).copy()

    # salary filter
    sat_df = sat_df[
        (sat_df["comp"].notna()) &
        (sat_df["comp"] >= salary_range[0]) &
        (sat_df["comp"] <= salary_range[1])
    ]

    if sat_df.empty:
        return pd.DataFrame(columns=[year_col, role_col, sat_col, "count"])

    job_sat = (
        sat_df
        .groupby([year_col, role_col])
        .agg(
            avg_sat=(sat_col, "mean"),
            count=(sat_col, "count"),
        )
        .reset_index()
    )

    return job_sat

def explode_skills(df: pd.DataFrame, skill_col: str, year_col: str = "year") -> pd.DataFrame:
    """
    Helper: turn a semicolon-separated skill column into one-row-per-skill.
    """
    tmp = df.dropna(subset=[skill_col, year_col]).copy()

    # split and explode
    tmp[skill_col] = tmp[skill_col].str.split(";")
    tmp = tmp.explode(skill_col)

    # clean whitespace
    tmp[skill_col] = tmp[skill_col].str.strip()
    tmp = tmp[tmp[skill_col] != ""]

    return tmp

SKILL_HAVE_COLS = {
    "Language": "language_have",
    "Database": "database_have",
    "Platform": "platform_have",
    "Web Framework": "webframe_have",
}
SKILL_WANT_COLS = {
    "Language": "language_want",
    "Database": "database_want",
    "Platform": "platform_want",
    "Web Framework": "webframe_want",
}

def compute_skill_counts(
    df: pd.DataFrame,
    skill_type: str,
    mapping: dict,
    year_col: str = "year",
) -> pd.DataFrame:
    """
    Compute skill counts by year.

    Args:
        df: Filtered survey DataFrame.
        skill_type: One of ["Language", "Database", "Platform", "Web Framework"].
        mapping: Dictionary mapping skill_type to column name (e.g., SKILL_HAVE_COLS or SKILL_WANT_COLS).
        year_col: Name of the year column.

    Returns:
        DataFrame with columns: year, skill, count
    """
    skill_col = mapping[skill_type]
    df = df.dropna(subset=[year_col]).copy()

    if df.empty:
        return pd.DataFrame(columns=[year_col, "skill", "count"])

    # explode chosen skill col
    exploded = explode_skills(df, skill_col=skill_col, year_col=year_col)
    if exploded.empty:
        return pd.DataFrame(columns=[year_col, "skill", "count"])

    skill_count = (
        exploded
        .groupby([year_col, skill_col])
        .size()
        .reset_index(name="count")
        .rename(columns={skill_col: "skill"})
    )

    return skill_count

def compute_learning_method_counts(
    df: pd.DataFrame,
    salary_range: tuple[float, float],
    learn_col: str = "learn_code",
    year_col: str = "year",
    top_n: int = 8,          # keep N biggest methods
    min_share: float = 0.02  # bucket anything < 2% into "Other"
) -> pd.DataFrame:
    """
    Explode a semicolon-separated 'learn_code' column and count each method.
    Returns columns: method, count, pct, pct_label.
    Small categories are grouped into 'Other' for readability.
    """
    if learn_col not in df.columns:
        return pd.DataFrame(columns=["method", "count", "pct", "pct_label"])
    
    # salary filter
    work = df[
        df["comp"].notna()
        & (df["comp"] >= salary_range[0])
        & (df["comp"] <= salary_range[1])
    ].copy()

    if work.empty:
        return pd.DataFrame(columns=["method", "count", "pct", "pct_label"])

    # reuse explode_skills
    exploded = explode_skills(df, skill_col=learn_col, year_col="year")  # year_col used only to drop NaN rows
    if exploded.empty:
        return pd.DataFrame(columns=["method", "count", "pct", "pct_label"])

    counts = (
        exploded.groupby(learn_col).size().reset_index(name="count")
        .rename(columns={learn_col: "method"})
        .sort_values("count", ascending=False)
    )

    total = counts["count"].sum()
    counts["pct"] = counts["count"] / total
    
    # keep top_n OR >= min_share; else others
    keep_mask = counts.index < top_n
    share_mask = counts["pct"] >= min_share
    keep = counts[keep_mask | share_mask]
    other = counts[~(keep_mask | share_mask)]

    if not other.empty:
        other_row = pd.DataFrame([{
            "method": "Other",
            "count": int(other["count"].sum()),
            "pct": other["pct"].sum()
        }])
        counts_simplified = (
            pd.concat([keep, other_row], ignore_index=True)
            .sort_values("count", ascending=False)
        )
    else:
        counts_simplified = keep

    counts_simplified["pct_label"] = (counts_simplified["pct"] * 100).round(0).astype(int).astype(str) + "%"
    return counts_simplified.reset_index(drop=True)

# ---------------------------------------------------------------------------
# Create charts 
# ---------------------------------------------------------------------------

def create_yearly_box_chart(stats_df: pd.DataFrame, year_col: str = "year") -> alt.Chart:
    """
    Create a box-style chart showing compensation distribution over years.

    Each year gets:
      - a vertical bar from Q1 to Q3
      - a median tick
    """
    if stats_df.empty:
        return alt.Chart(pd.DataFrame({"msg": ["No data for selected filters"]})).mark_text().encode(
            text="msg"
        )

    base = alt.Chart(stats_df)

    # IQR box
    iqr = base.mark_bar(size=20).encode(
        x=alt.X(f"{year_col}:O", title="Year"),
        y=alt.Y("q1_comp:Q", title="Compensation (USD)"),
        y2="q3_comp:Q",
        color=alt.value("#FDBA74")
    )

    # median line
    median = base.mark_tick(thickness=2, color="black", size=30).encode(
        x=alt.X(f"{year_col}:O"),
        y="median_comp:Q"
    )

    chart = alt.layer(
        iqr,
        median,
    ).properties(
        height=220
    )

    return chart

def create_job_role_line_chart(
    counts_df: pd.DataFrame,
    year_col: str = "year",
    role_col: str = "role",
) -> alt.Chart:
    """
    Line chart: x = year, y = count, color = role.
    """
    if counts_df.empty:
        return alt.Chart(pd.DataFrame({"msg": ["No data for selected filters"]})).mark_text().encode(
            text="msg"
        )

    # make sure year sorts nicely
    counts_df = counts_df.sort_values(by=[year_col, role_col])

    base = alt.Chart(counts_df).encode(
        x=alt.X(f"{year_col}:O", title="Year"),
        y=alt.Y("count:Q", title="Count"),
        color=alt.Color(
            f"{role_col}:N",
            title="Job Role",
            scale=alt.Scale(scheme="tableau20")  # adaptive palette
        ),
        tooltip=[f"{year_col}:O", f"{role_col}:N", "count:Q"],
    )

    line = base.mark_line(interpolate="monotone", strokeWidth=3)
    # you can add points if you like
    points = base.mark_circle(size=45)

    return (line + points).properties(height=440)

def create_job_sat_heatmap(
    sat_df: pd.DataFrame,
    year_col: str = "year",
    role_col: str = "role",
) -> alt.Chart:
    if sat_df.empty:
        return alt.Chart(pd.DataFrame({"msg": ["No satisfaction data for selection"]})).mark_text().encode(
            text="msg"
        )

    # sort roles so they don't jump around
    sat_df = sat_df.sort_values(by=[role_col, year_col])

    chart = (
        alt.Chart(sat_df)
        .mark_rect()
        .encode(
            x=alt.X(f"{year_col}:O", title="Year"),
            y=alt.Y(f"{role_col}:N", title="Job Role", sort="-x"),
            color=alt.Color(
                "avg_sat:Q",
                title="Job Sat",
                scale=alt.Scale(scheme="redyellowgreen"),
            ),
            tooltip=[
                alt.Tooltip(f"{year_col}:O", title="Year"),
                alt.Tooltip(f"{role_col}:N", title="Role"),
                alt.Tooltip("avg_sat:Q", title="Avg satisfaction",
                            format=".2f"),
                alt.Tooltip("count:Q", title="# responses"),
            ],
        )
        .properties(height=200)
    )

    return chart

def create_skill_line_chart(skills_df: pd.DataFrame) -> alt.Chart:
    if skills_df.empty:
        return alt.Chart(pd.DataFrame({"msg": ["No skill data for selection"]})).mark_text().encode(
            text="msg"
        )

    base = alt.Chart(skills_df).encode(
        x=alt.X("year:O", title="Year"),
        y=alt.Y("count:Q", title="Count"),
        color=alt.Color(
            "skill:N",
            title="Skill",
            scale=alt.Scale(scheme="tableau20"),
        ),
        tooltip=["year:O", "skill:N", "count:Q"],
    )

    lines = base.mark_line(interpolate="monotone", strokeWidth=3)
    points = base.mark_circle(size=40)

    return (lines + points).properties(height=420)

def create_learning_methods_pie(counts_df: pd.DataFrame, label_min_share: float = 0.0) -> alt.Chart:
    """
    Pie chart: slices by method, labels show %.
    """
    if counts_df.empty:
        return alt.Chart(pd.DataFrame({"msg": ["No learning-method data"]})).mark_text().encode(text="msg")

    base = alt.Chart(counts_df)

    pie = base.mark_arc(outerRadius=120, innerRadius=55).encode(
        theta=alt.Theta("count:Q", stack=True),
        color=alt.Color("method:N", title="Learning Method", scale=alt.Scale(scheme="tableau20")),
        tooltip=[
            alt.Tooltip("method:N", title="Method"),
            alt.Tooltip("count:Q", title="Count", format=","),
            alt.Tooltip("pct:Q", title="Share", format=".1%")
        ]
    )

    # only label slices with >= label_min_share to avoid clutter
    labels = base.transform_filter(
        alt.datum.pct >= label_min_share
    ).mark_text(radius=140, size=12).encode(
        theta=alt.Theta("count:Q", stack=True),
        text=alt.Text("pct_label:N"),
        color=alt.value("#333")
    )


    return (pie + labels).properties(height=250)

# ---------------------------------------------------------------------------
# Render dashboard
# ---------------------------------------------------------------------------

def render_multi_year(active_tab="Multi-Year") -> None:
    """Entry point for the Streamlit dashboard (Multi-Year Trends)."""
    # Page config is set in the parent application.  Do not call set_page_config here.

    if active_tab != "Multi-Year":
        return

    st.markdown("""
        <style>
        .sticky-right { position: sticky; top: 1rem; }
        </style>
        """, unsafe_allow_html=True)

    # ---------- load ----------
    # Load from Supabase rather than from a local CSV.  If the table or
    # credentials are missing this will return an empty DataFrame.
    df = load_responses_supabase()
    if df.empty:
        st.error("No data returned from Supabase. Check table name and credentials.")
        return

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

    # st.sidebar.header("Global Filters")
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
    country_options = sorted(df['country'].dropna().unique())
    ed_options = sorted(df['ed_level'].dropna().unique())
    role_options = sorted(df['role'].dropna().unique())

    selected_countries = st.sidebar.multiselect(
        "Country",
        options=country_options, default=[], placeholder="All countries")
    selected_ed_levels = st.sidebar.multiselect(
        "Education Level", options=ed_options, default=[], placeholder="All education levels")
    selected_roles = st.sidebar.multiselect(
        "Job Role", options=role_options, default=[], placeholder="All job roles"
    )

    filtered_df = apply_global_filters(
        df, selected_countries, selected_ed_levels, selected_roles)
    st.caption(f"**Responses after filtering:** {len(filtered_df):,}")

    # ------------------------ 2-column layout ------------------------
    # left col two rows (1 tile + 2 tiles); right col three rows
    left, right = st.columns([2, 1], gap="large")

    # === LEFT — Row 1: Job Role Trends (wide) ===
    with left:
        # native bordered container (the card)
        with st.container(border=True):
            st.markdown('<div class="tile">', unsafe_allow_html=True)
            sub_col, filter_col = st.columns([2, 1])
            with sub_col:
                st.subheader("Job Role Trends")
            with filter_col:
                comp_series = filtered_df["comp"].dropna()
                if not comp_series.empty:
                    comp_min, comp_max = float(
                        comp_series.min()), float(comp_series.max())
                    salary_range_roles = st.slider(
                        "Yearly Compensation Range (USD)",
                        min_value=comp_min,
                        max_value=comp_max,
                        value=(comp_min, comp_max),
                        key="salary_range_roles",
                    )
                else:
                    salary_range_roles = (0.0, 0.0)
            if comp_series.empty:
                st.info("No compensation data available.")
            else:
                counts_df = compute_role_counts(
                    filtered_df,
                    salary_range_roles,
                    year_col="year",
                    role_col="role",
                )
                if counts_df.empty:
                    st.info("No data for chosen roles/range.")
                else:
                    if not selected_roles:  # user didn't pick any global roles
                        top_roles = (
                            counts_df.groupby("role")["count"]
                            .sum()
                            .sort_values(ascending=False)
                            .head(5)
                            .index
                        )
                        counts_df = counts_df[counts_df["role"].isin(
                            top_roles)]
                        st.caption(
                            "Showing top 5 roles by total responses. Select roles in the sidebar to view specific ones.")
                    else:
                        counts_df = counts_df[counts_df["role"].isin(
                            selected_roles)]
                    trend_chart = create_job_role_line_chart(
                        counts_df,
                        year_col="year",
                        role_col="role",
                    )
                    st.altair_chart(trend_chart, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # === LEFT — Row 2: (A) Skills Worked With  (B) Skills Desired ===
        c1, c2 = st.columns(2, gap="large")

        # (A) Skills Worked With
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
                    skill_type = st.selectbox(
                        "",
                        ["Language", "Database", "Platform", "Web Framework"],
                        index=0,
                        key="skills_worked_type",
                        label_visibility="collapsed",
                    )

                # aggregate
                skills_counts = compute_skill_counts(
                    filtered_df,
                    skill_type=skill_type,
                    mapping=SKILL_HAVE_COLS,
                    year_col="year",
                )

                if skills_counts.empty:
                    st.info("No skill data for chosen filters/range.")
                else:
                    # figure out what skills are available for this type
                    available_skills = (
                        skills_counts["skill"]
                        .dropna()
                        .sort_values()
                        .unique()
                        .tolist()
                    )

                    # get top 3 by total count
                    top_skills = (
                        skills_counts.groupby("skill")["count"]
                        .sum()
                        .sort_values(ascending=False)
                        .head(3)
                        .index
                        .tolist()
                    )

                    # card-level multiselect
                    selected_skills_card = st.multiselect(
                        "Skills to display",
                        options=available_skills,
                        default=top_skills,
                        key=f"skills_worked_select_{skill_type.replace(' ', '_')}",
                        help="Pick which skills to show for this category.",
                    )

                    # apply the selection (fallback to top 3 if user cleared all)
                    if selected_skills_card:
                        skills_counts = skills_counts[
                            skills_counts["skill"].isin(selected_skills_card)
                        ]
                    else:
                        # user cleared everything, show top 3 again
                        skills_counts = skills_counts[
                            skills_counts["skill"].isin(top_skills)
                        ]
                        st.caption(
                            "No skills selected — showing top 5 for this category.")

                    # plot
                    skill_chart = create_skill_line_chart(skills_counts)
                    st.altair_chart(skill_chart, use_container_width=True)

                st.markdown('</div>', unsafe_allow_html=True)

        # (B) Skills Desired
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
                    skill_type = st.selectbox(
                        "",
                        ["Language", "Database", "Platform", "Web Framework"],
                        index=0,
                        key="skills_desired_type",
                        label_visibility="collapsed",
                    )

                # aggregate
                skills_counts = compute_skill_counts(
                    filtered_df,
                    skill_type=skill_type,
                    mapping=SKILL_WANT_COLS,
                    year_col="year",
                )

                if skills_counts.empty:
                    st.info("No skill data for chosen filters/range.")
                else:
                    # figure out what skills are available for this type
                    available_skills = (
                        skills_counts["skill"]
                        .dropna()
                        .sort_values()
                        .unique()
                        .tolist()
                    )

                    # get top 3 by total count
                    top_skills = (
                        skills_counts.groupby("skill")["count"]
                        .sum()
                        .sort_values(ascending=False)
                        .head(3)
                        .index
                        .tolist()
                    )

                    # card-level multiselect
                    selected_skills_card = st.multiselect(
                        "Skills to display",
                        options=available_skills,
                        default=top_skills,
                        key=f"skills_desired_select_{skill_type.replace(' ', '_')}",
                        help="Pick which skills to show for this category.",
                    )

                    # apply the selection (fallback to top 3 if user cleared all)
                    if selected_skills_card:
                        skills_counts = skills_counts[
                            skills_counts["skill"].isin(selected_skills_card)
                        ]
                    else:
                        # user cleared everything, show top 3 again
                        skills_counts = skills_counts[
                            skills_counts["skill"].isin(top_skills)
                        ]
                        st.caption(
                            "No skills selected — showing top 5 for this category.")

                    # plot
                    skill_chart = create_skill_line_chart(skills_counts)
                    st.altair_chart(skill_chart, use_container_width=True)

                st.markdown('</div>', unsafe_allow_html=True)

    # === RIGHT — (A) Median Salary  (B) Job Satisfaction  (C) Learning Methods ===
    with right:
        st.markdown("""
            <style>
            .sticky-right { position: sticky; top: 1rem; }
            </style>
            """, unsafe_allow_html=True)

        # (A) Median Salary
        with st.container(border=True):
            st.markdown('<div class="tile">', unsafe_allow_html=True)

            sub_col, filter_col = st.columns([2, 1])
            with sub_col:
                st.subheader("Median Salary Trend")
            with filter_col:
                comp_series = filtered_df["comp"].dropna()
                if not comp_series.empty:
                    comp_min, comp_max = float(
                        comp_series.min()), float(comp_series.max())
                    salary_range = st.slider(
                        "Yearly Compensation Range (USD)",
                        min_value=comp_min,
                        max_value=comp_max,
                        value=(comp_min, comp_max),
                        key="salary_range_multi",
                    )
                else:
                    salary_range = (0.0, 0.0)

            if comp_series.empty:
                st.info("No compensation data available.")
            else:
                comp_stats_year = compute_compensation_stats(
                    filtered_df, salary_range, year_col="year"
                )

                if comp_stats_year.empty:
                    st.info("No data for chosen filters/range.")
                else:
                    box_chart = create_yearly_box_chart(
                        comp_stats_year, year_col="year")
                    st.altair_chart(box_chart, use_container_width=True)

            st.markdown('</div>', unsafe_allow_html=True)

        # (B) Job Satisfaction
        with st.container(border=True):
            st.markdown('<div class="tile">', unsafe_allow_html=True)

            sub_col, filter_col = st.columns([2, 1])
            with sub_col:
                st.subheader("Job Satisfaction Over Time")
            with filter_col:
                comp_series = filtered_df["comp"].dropna()
                if not comp_series.empty:
                    comp_min, comp_max = float(
                        comp_series.min()), float(comp_series.max())
                    salary_range_sat = st.slider(
                        "Yearly Compensation Range (USD)",
                        min_value=comp_min,
                        max_value=comp_max,
                        value=(comp_min, comp_max),
                        key="salary_range_satisfaction",
                    )
                else:
                    salary_range_sat = (0.0, 0.0)

            if comp_series.empty:
                st.info("No compensation data available.")
            else:
                sat_df = compute_job_satisfaction(
                    filtered_df,
                    salary_range_sat,
                    year_col="year",
                    role_col="role",
                    sat_col="job_sat",
                )

                if sat_df.empty:
                    st.info("No satisfaction data for chosen filters/range.")
                else:
                    if not selected_roles:
                        # no roles chosen globally, show top 5 by number of responses
                        top_roles = (
                            sat_df.groupby("role")["count"]
                            .sum()
                            .sort_values(ascending=False)
                            .head(5)
                            .index
                        )
                        sat_df = sat_df[sat_df["role"].isin(top_roles)]
                        st.caption(
                            "Showing top 5 roles by # of satisfaction responses. Select roles in the sidebar to view others.")
                    else:
                        sat_df = sat_df[sat_df["role"].isin(selected_roles)]

                    heatmap = create_job_sat_heatmap(
                        sat_df,
                        year_col="year",
                        role_col="role",
                    )
                    st.altair_chart(heatmap, use_container_width=True)

            st.markdown('</div>', unsafe_allow_html=True)

        # (C) Learning Methods 
        with st.container(border=True):
            st.markdown('<div class="tile">', unsafe_allow_html=True)

            sub_col, filter_col = st.columns([2, 1])
            with sub_col:
                st.subheader("Learning Methods Used")
            with filter_col:
                comp_series = filtered_df["comp"].dropna()
                if not comp_series.empty:
                    comp_min, comp_max = float(comp_series.min()), float(comp_series.max())
                    salary_range_lm = st.slider(
                        "Yearly Compensation Range (USD)",
                        min_value=comp_min,
                        max_value=comp_max,
                        value=(comp_min, comp_max),
                        key="salary_range_learning_methods",
                    )
                else:
                    salary_range_lm = (0.0, 0.0)

            if comp_series.empty:
                st.info("No compensation data available.")
            else:
                lm_counts = compute_learning_method_counts(
                    filtered_df,
                    salary_range=salary_range_lm,
                    learn_col="learn_code",
                    year_col="year",
                    top_n=8,
                    min_share=None,
                )

                if lm_counts.empty:
                    st.info("No learning-method data for current filters.")
                else:
                    chart = create_learning_methods_pie(lm_counts, label_min_share=0.0)
                    st.altair_chart(chart, use_container_width=True)

            st.markdown('</div>', unsafe_allow_html=True)



if __name__ == "__main__":
    # When run directly, render the multi‑year dashboard.  A page
    # configuration will be set by Streamlit automatically for single page apps.
    render_multi_year(active_tab="Multi-Year")

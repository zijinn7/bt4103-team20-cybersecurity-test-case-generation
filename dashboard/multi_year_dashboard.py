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
from collections import Counter

# --- Interaction control helper ---


def set_interaction_enabled(enabled: bool):
    if not enabled:
        st.markdown("""
        <style>
        .block-container { pointer-events: none; }
        .loading-overlay {
            position: fixed; inset: 0;
            background: rgba(255,255,255,0.65);
            backdrop-filter: blur(2px);
            z-index: 10000;
            display: flex; align-items: center; justify-content: center;
            font-size: 1.1rem; font-weight: 600; color: #333;
        }
        </style>
        <div class="loading-overlay">Loading…</div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <style>
        .block-container { pointer-events: auto; }
        .loading-overlay { display: none; }
        </style>
        """, unsafe_allow_html=True)


# -------- Performance / Server Aggregation Config (no sampling) --------
# set to 1 to use Supabase views if present
USE_SERVER_AGG = os.environ.get("USE_SERVER_AGG", "0") == "1"

ROLE_COUNTS_VIEW = "so_role_counts_year"              # columns: year, role, count
# columns: year, avg_work_exp, min_comp, q1_comp, median_comp, mean_comp, q3_comp, max_comp, count
COMP_STATS_VIEW = "so_comp_stats_year"
# columns: year, role, avg_sat, count
JOB_SAT_VIEW = "so_job_sat_year_role"
# optional: columns: method, count
LEARN_METHOD_VIEW = "so_learning_method_counts"
# Skill views example naming (create if wanted):
# e.g. so_skill_have_counts_language (year, skill, count)
SKILL_HAVE_VIEW_PREFIX = "so_skill_have_counts_"
# e.g. so_skill_want_counts_language (year, skill, count)
SKILL_WANT_VIEW_PREFIX = "so_skill_want_counts_"

# Columns to project from Supabase (restored to fix NameError)
REQUIRED_COLUMNS = [
    "id",
    "year",
    "country",
    "ed_level",
    "role",
    "comp",
    "work_exp",
    "job_sat",
    "language_have", "database_have", "platform_have", "webframe_have",
    "language_want", "database_want", "platform_want", "webframe_want",
    "learn_code"
]

# Remove sampling constants & functions (sampling disabled)
# MAX_CLIENT_ROWS, SKILL_SAMPLE_ROWS, stratified_sample removed.


def optimize_types(df: pd.DataFrame) -> pd.DataFrame:
    """Convert low‑cardinality object columns to category and downcast numerics."""
    if df.empty:
        return df
    obj_cols = [c for c in df.columns if df[c].dtype == "object"]
    for c in obj_cols:
        uniq = df[c].nunique(dropna=True)
        if 0 < uniq <= 2000:  # heuristic
            df[c] = df[c].astype("category")
    # Downcast numeric
    for c in ["comp", "work_exp", "job_sat", "year", "id"]:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], downcast="float")
    return df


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
    df = optimize_types(df)
    # # st.caption(f"Loaded {len(df):,} rows (no sampling).")
    return df

# --- Fast, memory‑lean skill counting (no explode of full rows) ---


def fast_skill_counts(df: pd.DataFrame, skill_col: str, year_col: str = "year") -> pd.DataFrame:
    if skill_col not in df.columns or year_col not in df.columns or df.empty:
        return pd.DataFrame(columns=[year_col, "skill", "count"])
    subset = df[[year_col, skill_col]].dropna()
    if subset.empty:
        return pd.DataFrame(columns=[year_col, "skill", "count"])
    # Build (year, skill) counters directly
    combo_counter: Counter = Counter()
    for yr, skills_str in subset.itertuples(index=False):
        # split once per row
        for s in (skills_str.split(";") if isinstance(skills_str, str) else []):
            s_clean = s.strip()
            if s_clean:
                combo_counter[(yr, s_clean)] += 1
    if not combo_counter:
        return pd.DataFrame(columns=[year_col, "skill", "count"])
    records = [{"year": k[0], "skill": k[1], "count": v}
               for k, v in combo_counter.items()]
    out = pd.DataFrame(records)
    return out.sort_values(["year", "skill"]).reset_index(drop=True)


def compute_skill_counts(df: pd.DataFrame, skill_type: str, mapping: dict, year_col: str = "year") -> pd.DataFrame:
    # Server view path (only if USE_SERVER_AGG and view exists)
    if USE_SERVER_AGG:
        client = create_client(
            st.secrets["supabase"]["url"], st.secrets["supabase"]["key"])
        view_suffix = skill_type.lower().replace(" ", "_")
        # choose have vs want based on mapping identity
        prefix = SKILL_HAVE_VIEW_PREFIX if mapping is SKILL_HAVE_COLS else SKILL_WANT_VIEW_PREFIX
        view_name = f"{prefix}{view_suffix}"
        try:
            resp = client.table(view_name).select("*").execute()
            if not getattr(resp, "error", None) and resp.data:
                return pd.DataFrame(resp.data)
        except Exception:
            pass  # fall back
    skill_col = mapping[skill_type]
    return fast_skill_counts(df, skill_col=skill_col, year_col=year_col)

# --- Fast learning method counts (no explode of all columns) ---


def fast_learning_method_counts(
    df: pd.DataFrame,
    salary_range: tuple[float, float],
    learn_col: str = "learn_code",
    top_n: int = 8,
    min_share: float = 0.02
) -> pd.DataFrame:
    if learn_col not in df.columns or df.empty:
        return pd.DataFrame(columns=["method", "count", "pct", "pct_label"])
    work = df[
        df["comp"].notna()
        & (df["comp"] >= salary_range[0])
        & (df["comp"] <= salary_range[1])
    ][[learn_col]].dropna()
    if work.empty:
        return pd.DataFrame(columns=["method", "count", "pct", "pct_label"])
    cnt = Counter()
    for methods_str in work[learn_col]:
        for m in (methods_str.split(";") if isinstance(methods_str, str) else []):
            m_clean = m.strip()
            if m_clean:
                cnt[m_clean] += 1
    if not cnt:
        return pd.DataFrame(columns=["method", "count", "pct", "pct_label"])
    df_counts = pd.DataFrame([{"method": k, "count": v}
                             for k, v in cnt.items()]).sort_values("count", ascending=False)
    total = df_counts["count"].sum()
    df_counts["pct"] = df_counts["count"] / total
    # bucket
    keep_mask = (df_counts.index < top_n) | (df_counts["pct"] >= min_share)
    keep = df_counts[keep_mask]
    other = df_counts[~keep_mask]
    if not other.empty:
        keep = pd.concat([
            keep,
            pd.DataFrame(
                [{"method": "Other", "count": other["count"].sum(), "pct": other["pct"].sum()}])
        ], ignore_index=True)
    keep["pct_label"] = (
        keep["pct"] * 100).round(0).astype(int).astype(str) + "%"
    return keep.sort_values("count", ascending=False).reset_index(drop=True)


def compute_learning_method_counts(
    df: pd.DataFrame,
    salary_range: tuple[float, float],
    learn_col: str = "learn_code",
    year_col: str = "year",  # unused now, kept for signature compatibility
    top_n: int = 8,
    min_share: float = 0.02
) -> pd.DataFrame:
    if USE_SERVER_AGG:
        # attempt server view first
        try:
            client = create_client(
                st.secrets["supabase"]["url"], st.secrets["supabase"]["key"])
            resp = client.table(LEARN_METHOD_VIEW).select("*").execute()
            if not getattr(resp, "error", None) and resp.data:
                dfv = pd.DataFrame(resp.data)
                # server view may not be salary-filtered; apply range locally
                return fast_learning_method_counts(df, salary_range, learn_col, top_n, min_share)
        except Exception:
            pass
    return fast_learning_method_counts(df, salary_range, learn_col, top_n, min_share)

# --- Optional server-side aggregated fetchers for large tables (fallback to local compute) ---


def fetch_role_counts_server(df_filtered: pd.DataFrame, salary_range: tuple[float, float]) -> pd.DataFrame:
    if not USE_SERVER_AGG:
        return compute_role_counts(df_filtered, salary_range)
    try:
        client = create_client(
            st.secrets["supabase"]["url"], st.secrets["supabase"]["key"])
        resp = client.table(ROLE_COUNTS_VIEW).select("*").execute()
        if getattr(resp, "error", None) or not resp.data:
            return compute_role_counts(df_filtered, salary_range)
        out = pd.DataFrame(resp.data)
        # salary range applied locally if view not pre-filtered
        return out
    except Exception:
        return compute_role_counts(df_filtered, salary_range)


def fetch_comp_stats_server(df_filtered: pd.DataFrame, salary_range: tuple[float, float]) -> pd.DataFrame:
    if not USE_SERVER_AGG:
        return compute_compensation_stats(df_filtered, salary_range)
    try:
        client = create_client(
            st.secrets["supabase"]["url"], st.secrets["supabase"]["key"])
        resp = client.table(COMP_STATS_VIEW).select("*").execute()
        if getattr(resp, "error", None) or not resp.data:
            return compute_compensation_stats(df_filtered, salary_range)
        return pd.DataFrame(resp.data)
    except Exception:
        return compute_compensation_stats(df_filtered, salary_range)


def fetch_job_sat_server(df_filtered: pd.DataFrame, salary_range: tuple[float, float]) -> pd.DataFrame:
    if not USE_SERVER_AGG:
        return compute_job_satisfaction(df_filtered, salary_range)
    try:
        client = create_client(
            st.secrets["supabase"]["url"], st.secrets["supabase"]["key"])
        resp = client.table(JOB_SAT_VIEW).select("*").execute()
        if getattr(resp, "error", None) or not resp.data:
            return compute_job_satisfaction(df_filtered, salary_range)
        return pd.DataFrame(resp.data)
    except Exception:
        return compute_job_satisfaction(df_filtered, salary_range)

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
        color=alt.Color("method:N", title="Learning Method",
                        scale=alt.Scale(scheme="tableau20")),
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
    if active_tab != "Multi-Year":
        return

    st.markdown("""
        <style>
        .sticky-right { position: sticky; top: 1rem; }
        </style>
        """, unsafe_allow_html=True)

    try:
        set_interaction_enabled(False)  # disable interactions while building

        # ---------- load ----------
        df = load_responses_supabase()
        if df.empty:
            st.error(
                "No data returned from Supabase. Check table name and credentials.")
            return  # early exit; finally will re-enable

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
                    # replace role counts fetch
                    counts_df = fetch_role_counts_server(
                        filtered_df, salary_range_roles)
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
                                skills_counts["skill"].isin(
                                    selected_skills_card)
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
                                skills_counts["skill"].isin(
                                    selected_skills_card)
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
                    # replace compensation stats fetch
                    comp_stats_year = fetch_comp_stats_server(
                        filtered_df, salary_range)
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
                    # replace job satisfaction fetch
                    sat_df = fetch_job_sat_server(
                        filtered_df, salary_range_sat)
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
                            sat_df = sat_df[sat_df["role"].isin(
                                selected_roles)]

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
                        comp_min, comp_max = float(
                            comp_series.min()), float(comp_series.max())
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
                        chart = create_learning_methods_pie(
                            lm_counts, label_min_share=0.0)
                        st.altair_chart(chart, use_container_width=True)

                st.markdown('</div>', unsafe_allow_html=True)

    finally:
        # Always re-enable interaction (success, error, or exception)
        set_interaction_enabled(True)


if __name__ == "__main__":
    # When run directly, render the multi‑year dashboard.  A page
    # configuration will be set by Streamlit automatically for single page apps.
    render_multi_year(active_tab="Multi-Year")

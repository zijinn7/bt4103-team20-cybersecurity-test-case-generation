"""
One‑Year (2025) Dashboard – Stack Overflow Developer Survey
----------------------------------------------------------

This Streamlit application implements the “2025 Global Landscape” dashboard
for the Stack Overflow Developer Survey using a local DuckDB database.  The
interface follows the layout and filtering behaviour described in your
design document: a left sidebar provides high‑level filters (country and
education level) and each chart offers its own additional controls.  The
dashboard comprises five visualisations:

1. **Salary and Experience by Role** – a scatter plot summarising median
   compensation against average professional experience for every job role.
2. **Job Role Distribution** – a bar chart showing the popularity of each
   role with a slider to restrict respondents by years of experience.
3. **Salary Distribution by Role** – a compact box‑and‑whisker style
   summary for selected roles with a salary range slider.
4. **Worked With vs Desired Skills** – a placeholder for your future
   comparison of skills respondents have used versus those they want to
   learn.
5. **Job Satisfaction by Role** – a bar chart of mean job satisfaction
   scores with an optional role filter.

The application loads the raw survey CSV into DuckDB on first run.  It
standardises a handful of country names and converts compensation,
experience and satisfaction fields to numeric types.  All job role names are
preserved exactly as reported.  DuckDB is used as the local database,
but most computations are performed in pandas for simplicity.  When you
eventually connect to an online database, you can replace the data
loading function with a BigQuery or Snowflake reader without altering
the chart logic.

Usage:
    streamlit run one_year_dashboard_duckdb.py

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


# Path to the survey results CSV.  Update this if your dataset lives in
# another location.  The default expects the file in the working directory.
CSV_PATH = '../data/raw/survey_results_public.csv'


@st.cache_data(show_spinner=False)
def load_responses(csv_path: str) -> pd.DataFrame:
    """Load the survey data into a pandas DataFrame using DuckDB.

    The function reads the CSV via DuckDB’s `read_csv_auto` and creates a
    table named `responses` with selected columns.  It then standardises
    several country names and converts numeric columns to floats.  Finally
    it returns the entire table as a pandas DataFrame.

    Args:
        csv_path: Path to the Stack Overflow survey CSV.

    Returns:
        A DataFrame containing cleaned survey responses.
    """
    con = duckdb.connect()
    # Build the SQL for reading and renaming columns
    con.execute(
        f"""
        CREATE OR REPLACE TABLE responses AS
        SELECT
            ResponseId AS response_id,
            EdLevel AS ed_level,
            Country AS country,
            DevType AS role,
            WorkExp AS work_exp,
            ConvertedCompYearly AS comp,
            LanguageHaveWorkedWith AS language_have,
            LanguageWantToWorkWith AS language_want,
            DatabaseHaveWorkedWith AS database_have,
            DatabaseWantToWorkWith AS database_want,
            PlatformHaveWorkedWith AS platform_have,
            PlatformWantToWorkWith AS platform_want,
            WebframeHaveWorkedWith AS webframe_have,
            WebframeWantToWorkWith AS webframe_want,
            DevEnvsHaveWorkedWith AS devenvs_have,
            DevEnvsWantToWorkWith AS devenvs_want,
            JobSat AS job_sat
        FROM read_csv_auto('{csv_path}', AUTO_DETECT=TRUE, IGNORE_ERRORS=TRUE);
        """
    )

    # Standardise country names via SQL updates.  The replacements mirror
    # those used in the exploratory notebook.  Two update statements are
    # combined to avoid duplication.
    con.execute(
        """
        UPDATE responses
        SET country = CASE
            WHEN country = 'United States of America' THEN 'United States'
            WHEN country = 'United Kingdom of Great Britain and Northern Ireland' THEN 'United Kingdom'
            WHEN country = 'Republic of Korea' THEN 'South Korea'
            WHEN country = 'Republic of Moldova' THEN 'Moldova'
            WHEN country IN ('Republic of North Macedonia', 'The former Yugoslav Republic of Macedonia') THEN 'North Macedonia'
            WHEN country = 'Democratic People''s Republic of Korea' THEN 'North Korea'
            WHEN country = 'Iran, Islamic Republic of...' THEN 'Iran'
            ELSE country
        END;
        """
    )
    con.execute(
        """
        UPDATE responses
        SET country = CASE
            WHEN country = 'United Republic of Tanzania' THEN 'Tanzania'
            WHEN country = 'Libyan Arab Jamahiriya' THEN 'Libya'
            WHEN country = 'Lao People''s Democratic Republic' THEN 'Laos'
            WHEN country = 'Congo, Republic of the...' THEN 'Republic of the Congo'
            WHEN country = 'Russian Federation' THEN 'Russia'
            WHEN country = 'Venezuela, Bolivarian Republic of...' THEN 'Venezuela'
            WHEN country = 'Syrian Arab Republic' THEN 'Syria'
            WHEN country = 'Côte d''Ivoire' THEN 'Ivory Coast'
            WHEN country = 'Micronesia, Federated States of...' THEN 'Micronesia'
            WHEN country = 'Hong Kong (S.A.R.)' THEN 'Hong Kong'
            ELSE country
        END;
        """
    )

    # Pull the table into pandas for further processing
    df = con.execute("SELECT * FROM responses").df()

    # Convert numeric columns to floats for consistency
    df['comp'] = pd.to_numeric(df['comp'], errors='coerce')
    df['work_exp'] = pd.to_numeric(df['work_exp'], errors='coerce')
    df['job_sat'] = pd.to_numeric(df['job_sat'], errors='coerce')

    return df


def apply_global_filters(
    df: pd.DataFrame,
    selected_countries: List[str],
    selected_ed_levels: List[str],
) -> pd.DataFrame:
    """Return a new DataFrame filtered by country and education level.

    If a filter list is empty, that criterion is ignored (i.e., all values
    are retained for that column).  The original DataFrame is not modified.

    Args:
        df: The survey responses DataFrame.
        selected_countries: List of countries chosen by the user.
        selected_ed_levels: List of education levels chosen by the user.

    Returns:
        A filtered copy of the DataFrame.
    """
    filtered = df.copy()
    if selected_countries:
        filtered = filtered[filtered['country'].isin(selected_countries)]
    if selected_ed_levels:
        filtered = filtered[filtered['ed_level'].isin(selected_ed_levels)]
    return filtered


def compute_role_distribution(
    df: pd.DataFrame,
    exp_range: Tuple[float, float]
) -> pd.DataFrame:
    """Compute counts of respondents per role within an experience range.

    Args:
        df: Filtered responses DataFrame.
        exp_range: A tuple (min_years, max_years) restricting work experience.

    Returns:
        A DataFrame with columns 'role' and 'count', sorted descending by count.
    """
    mask = df['work_exp'].isna() | ((df['work_exp'] >= exp_range[0])
                                    & (df['work_exp'] <= exp_range[1]))
    counts = df.loc[mask, 'role'].value_counts().reset_index()
    counts.columns = ['role', 'count']
    return counts


def compute_compensation_stats(
    df: pd.DataFrame,
    selected_roles: List[str],
    salary_range: Tuple[float, float]
) -> pd.DataFrame:
    """Compute compensation and experience statistics grouped by role.

    Roles without any compensation data are excluded.  If selected_roles
    is empty, all roles in the filtered DataFrame are considered.

    Args:
        df: Filtered responses DataFrame.
        selected_roles: Roles selected for the salary distribution chart.
        salary_range: A tuple (min_salary, max_salary) used to restrict
            compensation values for the quartile calculations.

    Returns:
        A DataFrame indexed by role with columns: avg_work_exp, min_comp,
        q1_comp, median_comp, mean_comp, q3_comp, max_comp, count.
    """
    comp_df = df.dropna(subset=['comp', 'work_exp']).copy()
    # Apply role filter if provided
    if selected_roles:
        comp_df = comp_df[comp_df['role'].isin(selected_roles)]
    # Apply salary range filter
    comp_df = comp_df[(comp_df['comp'] >= salary_range[0]) &
                      (comp_df['comp'] <= salary_range[1])]
    if comp_df.empty:
        return pd.DataFrame()
    grouped = comp_df.groupby('role')
    stats = grouped.agg(
        avg_work_exp=('work_exp', 'mean'),
        min_comp=('comp', 'min'),
        q1_comp=('comp', lambda x: x.quantile(0.25)),
        median_comp=('comp', 'median'),
        mean_comp=('comp', 'mean'),
        q3_comp=('comp', lambda x: x.quantile(0.75)),
        max_comp=('comp', 'max'),
        count=('comp', 'count'),
    ).reset_index()
    # Round numeric columns for display
    numeric_cols = ['avg_work_exp', 'min_comp', 'q1_comp',
                    'median_comp', 'mean_comp', 'q3_comp', 'max_comp']
    stats[numeric_cols] = stats[numeric_cols].apply(
        lambda col: col.astype(float))
    return stats


def compute_job_satisfaction(
    df: pd.DataFrame,
    selected_roles: List[str]
) -> pd.DataFrame:
    """Compute mean job satisfaction per role.

    Args:
        df: Filtered responses DataFrame.
        selected_roles: Optional list of roles to display.  If empty, all
            roles are included.

    Returns:
        A DataFrame with columns 'role' and 'avg_sat'.
    """
    sat_df = df.dropna(subset=['job_sat']).copy()
    if selected_roles:
        sat_df = sat_df[sat_df['role'].isin(selected_roles)]
    if sat_df.empty:
        return pd.DataFrame()
    sats = sat_df.groupby('role')['job_sat'].mean().reset_index(name='avg_sat')
    return sats


SKILL_COLS = {
    "Language": ("language_have", "language_want"),
    "Database": ("database_have", "database_want"),
    "Web Framework": ("webframe_have", "webframe_want"),
    "Cloud Platform": ("platform_have", "platform_want"),
    "Dev Environment": ("devenvs_have", "devenvs_want"),
}
def compute_skills_pct(
    df: pd.DataFrame,
    skill_type: str,
    selected_roles: List[str] | None = None,
) -> pd.DataFrame:
    """Compute worked/want percentages 

    Args:
        df: Filtered responses DataFrame.
        skill_type:
        selected_roles: rows are filtered by selected_roles (if provided).

    Returns:
        A DataFrame with columns 'skill', 'worked_pct', 'want_pct'
    """
    if skill_type not in SKILL_COLS:
        return pd.DataFrame(columns=["skill", "worked_pct", "want_pct"])

    have_col, want_col = SKILL_COLS[skill_type]

    data = df.copy()
    if selected_roles:
        data = data[data["role"].isin(selected_roles)]
    
    # drop na
    data[have_col] = data[have_col].replace("NA", pd.NA)
    data[want_col] = data[want_col].replace("NA", pd.NA)
    data = data.dropna(subset=[have_col, want_col], how="all")
    if data.empty:
        return pd.DataFrame(columns=["skill", "worked_pct", "want_pct"])

    # denominator = all respondents after global (and role) filters
    denom = max(len(data), 1)

    def split_count(col: str) -> pd.Series:
        s = (
            data[col]
            .astype(str)
            .str.split(";")
            .explode()
            .str.strip()
        )
        s = s[s.ne("")]  # drop empty tokens
        return s.value_counts()

    worked_counts = split_count(have_col)
    want_counts = split_count(want_col)

    # total respondents who mentioned each skill (in either column)
    total_counts = worked_counts.add(want_counts, fill_value=0)
    
    # build table
    all_skills = sorted(set(worked_counts.index).union(set(want_counts.index)))
    out = pd.DataFrame({"skill": all_skills})
    out["worked_pct"] = out["skill"].map(lambda k: 100.0 * worked_counts.get(k, 0) / denom)
    out["want_pct"] = out["skill"].map(lambda k: 100.0 * want_counts.get(k, 0) / denom)
    out["count"] = out["skill"].map(lambda k: total_counts.get(k, 0))

    # sort by most mentioned, top 10
    out = out.sort_values("count", ascending=False).head(10).reset_index(drop=True)
    
    return out


def create_scatter_chart(stats_df: pd.DataFrame) -> alt.Chart:
    """Build an Altair scatter plot for salary vs experience by role.

    Points are coloured by respondent count (color gradient) and sized by median compensation.

    Args:
        stats_df: DataFrame produced by `compute_compensation_stats` (for
            all roles).

    Returns:
        An Altair Chart object.
    """
    # Guard against empty data
    if stats_df.empty:
        return alt.Chart(pd.DataFrame(columns=['avg_work_exp', 'median_comp'])).mark_circle()
    base = alt.Chart(stats_df).mark_circle().encode(
        x=alt.X('avg_work_exp:Q', title='Average Years of Experience',
                axis=alt.Axis(labelFontSize=8, titleFontSize=10)),
        y=alt.Y('median_comp:Q', title='Median Compensation (USD)',
                axis=alt.Axis(labelFontSize=8, titleFontSize=10)),
        color=alt.Color('count:Q',
                        scale=alt.Scale(
                            # Replace with your desired start and end colors
                            range=["#884DFF", 'yellow']
                        ),
                        legend=alt.Legend(
                            title='Number of Respondents',
                            titleOrient='left',
                            orient='right',
                            symbolSize=30, labelFontSize=8, titleFontSize=10)),
        tooltip=['role', 'avg_work_exp', 'median_comp', 'mean_comp', 'count']
    ).properties(height=365)
    return base


def create_role_bar_chart(role_counts: pd.DataFrame) -> alt.Chart:
    """Create a bar chart for job role distribution.

    Args:
        role_counts: DataFrame with columns 'role' and 'count'.

    Returns:
        An Altair Chart object showing counts per role.
    """
    if role_counts.empty:
        return alt.Chart(pd.DataFrame(columns=['role', 'count'])).mark_bar()
    return (
        alt.Chart(role_counts)
        .mark_bar(color='#C5A8FF')  # "#0095FF")
        .encode(
            x=alt.X('count:Q', title='Number of Respondents'),
            y=alt.Y('role:N', sort='-x', title='Job Role'),
            tooltip=['role', 'count']
        )
        .properties(height=420)
    )


def create_box_chart(stats_df: pd.DataFrame, selected_roles: List[str]) -> alt.Chart:
    """Create a box‑whisker style chart to display salary statistics.

    The chart shows each selected role on the y‑axis with the min, q1,
    median, q3 and max compensation values drawn horizontally.  Altair’s
    layered charts are used to simulate a box plot because native box
    plots are not directly supported in Streamlit’s default chart API.

    Args:
        stats_df: DataFrame produced by `compute_compensation_stats`.
        selected_roles: List of roles for which statistics were computed.

    Returns:
        An Altair Chart object representing the box charts.
    """
    if stats_df.empty:
        return alt.Chart(pd.DataFrame(columns=['role', 'median_comp'])).mark_point()
    # Filter the stats_df to only selected roles (if provided)
    if selected_roles:
        stats_df = stats_df[stats_df['role'].isin(selected_roles)]
    # Melt the DataFrame into long format for whiskers and boxes
    # We'll draw segments for min->max and q1->q3, with a point for the median
    return (
        alt.layer(
            # Whiskers
            # alt.Chart(stats_df).mark_rule().encode(
            #     y=alt.Y('role:N', title='Job Role', sort='-x'),
            #     x='min_comp:Q',
            #     x2='max_comp:Q'
            # ),
            # Boxes (interquartile range)
            alt.Chart(stats_df).mark_bar(size=10).encode(
                y=alt.Y('role:N', sort='-x'),
                x='q1_comp:Q',
                x2='q3_comp:Q',
                color=alt.value('#FDBA74')  # '#94c3f4')
            ),
            # Median line
            alt.Chart(stats_df).mark_tick(color='black').encode(
                y=alt.Y('role:N', sort='-x'),
                x='median_comp:Q'
            )
        ).properties(height=920)  # , width=350)
    )


def create_satisfaction_bar_chart(sat_df: pd.DataFrame) -> alt.Chart:
    """Create a bar chart for average job satisfaction by role."""
    if sat_df.empty:
        return alt.Chart(pd.DataFrame(columns=['role', 'avg_sat'])).mark_bar()
    return (
        alt.Chart(sat_df)
        .mark_bar(color="#00E096")
        .encode(
            x=alt.X('avg_sat:Q', title='Average Job Satisfaction'),
            y=alt.Y('role:N', sort='-x', title='Job Role'),
            # color=alt.Color('avg_sat:Q', scale=alt.Scale(scheme='greens')),
            tooltip=['role', 'avg_sat']
        )
        .properties(height=420)
    )

def create_skills_diverging_dot_chart(skills_df: pd.DataFrame, title: str) -> alt.Chart:
    """Create a diverging dot plot for worked with vs desired skills. """
    if skills_df.empty:
        return alt.Chart(pd.DataFrame({"msg": ["No data"]})).mark_text().encode(text="msg:N")

    skills_df = skills_df.copy()
    skills_df["skill"] = pd.Categorical(skills_df["skill"], categories=list(skills_df["skill"]), ordered=True)

    base = alt.Chart(skills_df).properties(height=120 + 28 * len(skills_df), title=title)

    base = base.transform_calculate(
        worked_label="format(datum.worked_pct, '.1f') + '%'",
        want_label="format(datum.want_pct, '.1f') + '%'"
    )

    # placeholder colours for now 
    colour_worked = "#4F46E5"
    colour_want = "#A78BFA"

    # two-tone track
    skills_df["midpoint"] = (skills_df["worked_pct"] + skills_df["want_pct"]) / 2

    track_work = base.mark_rule(strokeWidth=5, color=colour_worked, opacity=0.7).encode(
        y=alt.Y("skill:N", title=""),
        x="worked_pct:Q",
        x2="midpoint:Q"
    )

    track_want = base.mark_rule(strokeWidth=5, color=colour_want, opacity=0.7).encode(
        y=alt.Y("skill:N", title=""),
        x="midpoint:Q",
        x2="want_pct:Q"
    )

    # dots 
    dot_worked = base.mark_point(
        size=110, filled=True, color=colour_worked
    ).encode(
        y="skill:N",
        x=alt.X("worked_pct:Q", scale=alt.Scale(domain=[0, 100]), title="Percentage"),
        tooltip=[
            alt.Tooltip("skill:N", title="Skill"),
            alt.Tooltip("worked_pct:Q", title="Worked With", format=".1f"),
        ],
    )

    dot_want = base.mark_point(
        size=110, filled=True, color=colour_want 
    ).encode(
        y="skill:N",
        x=alt.X("want_pct:Q", scale=alt.Scale(domain=[0, 100])),
        tooltip=[
            alt.Tooltip("skill:N", title="Skill"),
            alt.Tooltip("want_pct:Q", title="Want To Work With", format=".1f"),
        ],
    )

    # % labels beside dots
    # worked with
    text_work_left = base.transform_filter(
        "datum.worked_pct <= datum.want_pct"
    ).mark_text(
        align='right', dx=-10, baseline='middle', color=colour_worked, fontSize=11
    ).encode(
        y="skill:N", x="worked_pct:Q", text="worked_label:N"
    )

    text_work_right = base.transform_filter(
        "datum.worked_pct > datum.want_pct"
    ).mark_text(
        align='left', dx=10, baseline='middle', color=colour_worked, fontSize=11
    ).encode(
        y="skill:N", x="worked_pct:Q", text="worked_label:N"
    )

    # want to work with
    text_want_right = base.transform_filter(
        "datum.want_pct >= datum.worked_pct"
    ).mark_text(
        align='left', dx=10, baseline='middle', color=colour_want, fontSize=11
    ).encode(
        y="skill:N", x="want_pct:Q", text="want_label:N"
    )

    text_want_left = base.transform_filter(
        "datum.want_pct < datum.worked_pct"
    ).mark_text(
        align='right', dx=-10, baseline='middle', color=colour_want, fontSize=11
    ).encode(
        y="skill:N", x="want_pct:Q", text="want_label:N"
    )

    # combine layers
    chart = (track_work + track_want + dot_worked + dot_want + text_work_left + text_work_right + text_want_left + text_want_right).configure_view(
        strokeOpacity=0
    ).configure_axisX(
        grid=True, gridOpacity=0.08, tickCount=11
    ).configure_title(
        fontSize=14, anchor='start'
    )

    return chart


# def main() -> None:
#     """Entry point for the Streamlit dashboard."""
#     st.set_page_config(page_title="2025 Global Landscape", layout="wide")
#     # st.title("2025 Global Landscape – One‑Year Dashboard")

#     # Load data
#     if not os.path.isfile(CSV_PATH):
#         st.error(
#             f"CSV file not found at {CSV_PATH}. Please update CSV_PATH with the correct location.")
#         return
#     df = load_responses(CSV_PATH)

#     # Sidebar – global filters
#     st.sidebar.header("Filters")
#     country_options = sorted(df['country'].dropna().unique())
#     ed_options = sorted(df['ed_level'].dropna().unique())
#     selected_countries = st.sidebar.multiselect(
#         "Country", options=country_options, default=[])
#     selected_ed_levels = st.sidebar.multiselect(
#         "Education Level", options=ed_options, default=[])
#     # Apply global filters
#     filtered_df = apply_global_filters(
#         df, selected_countries, selected_ed_levels)

#     # Inform the user of the number of responses after filtering
#     st.markdown(f"**Responses after filtering:** {len(filtered_df):,}")

#     # Prepare distinct role list for per‑chart filters
#     distinct_roles = sorted(filtered_df['role'].dropna().unique().tolist())

#     # Layout: first row – 3 charts
#     row1 = st.columns([2.5, 1.5, 1.3])

#     # Chart 1: Salary & Experience by Role (scatter)
#     with row1[0]:
#         st.subheader("Salary and Experience by Role")
#         st.caption(
#             "Median compensation vs. average years of experience for each role")
#         # Compute compensation stats for all roles (no role filter here) but restrict to salary range from global filter
#         # Determine global salary limits for slider
#         comp_nonnull = filtered_df['comp'].dropna()
#         if comp_nonnull.empty:
#             st.info("No compensation data available for the selected filters.")
#         else:
#             min_comp = float(comp_nonnull.min())
#             max_comp = float(comp_nonnull.max())
#             # Use the entire range by default
#             comp_stats_all = compute_compensation_stats(
#                 filtered_df,
#                 selected_roles=[],
#                 salary_range=(min_comp, max_comp)
#             )
#             scatter_chart = create_scatter_chart(comp_stats_all)
#             st.altair_chart(scatter_chart, use_container_width=True)

#     # Chart 2: Job Role Distribution (bar)
#     with row1[1]:
#         st.subheader("Job Role Distribution")
#         st.caption(
#             "Counts of respondents by role within the selected experience range")
#         # Experience range slider
#         exp_nonnull = filtered_df['work_exp'].dropna()
#         if exp_nonnull.empty:
#             exp_min, exp_max = 0.0, 0.0
#         else:
#             exp_min, exp_max = float(
#                 exp_nonnull.min()), float(exp_nonnull.max())
#         exp_range = st.slider(
#             "Experience Range (years)",
#             min_value=exp_min,
#             max_value=exp_max,
#             value=(exp_min, exp_max)
#         )
#         role_counts = compute_role_distribution(filtered_df, exp_range)
#         bar_chart_roles = create_role_bar_chart(role_counts)
#         st.altair_chart(bar_chart_roles, use_container_width=True)

#     # Chart 3: Salary Distribution by Role (box/whisker)
#     with row1[2]:
#         st.subheader("Salary Distribution by Role")
#         st.caption("Quartile and range statistics for selected roles")
#         # Role selection for this chart (multi-select)
#         selected_roles_salary = st.multiselect(
#             "Select Roles (leave empty for all)",
#             options=distinct_roles,
#             default=[],
#             help="Choose which roles to include in the salary distribution chart."
#         )
#         # Salary range slider specific to this chart
#         comp_nonnull_chart = filtered_df['comp'].dropna()
#         if comp_nonnull_chart.empty:
#             st.info("No compensation data available to compute quartiles.")
#         else:
#             comp_min, comp_max = float(comp_nonnull_chart.min()), float(
#                 comp_nonnull_chart.max())
#             salary_range = st.slider(
#                 "Compensation Range (USD)",
#                 min_value=comp_min,
#                 max_value=comp_max,
#                 value=(comp_min, comp_max)
#             )
#             comp_stats = compute_compensation_stats(
#                 filtered_df, selected_roles_salary, salary_range)
#             if comp_stats.empty:
#                 st.info("No data available for the selected roles and salary range.")
#             else:
#                 box_chart = create_box_chart(comp_stats, selected_roles_salary)
#                 st.altair_chart(box_chart, use_container_width=True)

#     # Layout: second row – 2 charts
#     row2 = st.columns([2.5, 1.5])

#     # Chart 4: Worked with vs Desired Skills – placeholder
#     with row2[0]:
#         st.subheader("Worked With vs Desired Skills")
#         st.caption(
#             "A placeholder for the skills comparison chart. Choose a skill type and role to explore.")
#         # Skill type selection – currently unused but reserved for future implementation
#         skill_types = ['Language', 'Database', 'Web Framework',
#                        'Cloud Platform', 'Development Environment']
#         _ = st.selectbox("Skill Type", options=skill_types, index=0)
#         st.info("This area will display a comparison of skills respondents have used versus those they wish to work with. Implementation coming soon.")

#     # Chart 5: Job Satisfaction by Role (bar)
#     with row2[1]:
#         st.subheader("Job Satisfaction by Role")
#         st.caption("Average job satisfaction score per role")
#         # Role selection for satisfaction chart (optional)
#         selected_roles_sat = st.multiselect(
#             "Select Roles (leave empty for all)",
#             options=distinct_roles,
#             default=[],
#             key="satisfaction_roles"
#         )
#         sat_df = compute_job_satisfaction(filtered_df, selected_roles_sat)
#         if sat_df.empty:
#             st.info("No job satisfaction data available for the selected roles.")
#         else:
#             sat_chart = create_satisfaction_bar_chart(sat_df)
#             st.altair_chart(sat_chart, use_container_width=True)
def main() -> None:
    """Entry point for the Streamlit dashboard (2025 Global Landscape)."""
    st.set_page_config(page_title="2025 Global Landscape", layout="wide")

    # ---------- page CSS: card spacing + (optional) sticky right column ----------
    # st.markdown("""
    #     <style>
    #     .tile {
    #         padding: 0.8rem 1rem;
    #         background: var(--background-color);
    #         border-radius: 14px;
    #         border: 1px solid rgba(0,0,0,0.06);
    #         margin-bottom: 1.2rem;
    #     }
    #     .tile h3 {margin: 0 0 .25rem 0;}
    #     .sticky-right {position: sticky; top: 1rem; background: var(--secondary-background-color);}
    #     </style>
    # """, unsafe_allow_html=True)
    st.markdown("""
        <style>
        .sticky-right { position: sticky; top: 1rem; }
        </style>
        """, unsafe_allow_html=True)

    # ---------- load ----------
    if not os.path.isfile(CSV_PATH):
        st.error(f"CSV file not found at {CSV_PATH}. Please update CSV_PATH.")
        return
    df = load_responses(CSV_PATH)

    # ---------- sidebar (global filters applied to all tiles) ----------
    # Make sidebar narrower via injected CSS
    # st.markdown("""
    #     <style>
    #     [data-testid="stSidebar"] {
    #         min-width: 180px;
    #         max-width: 180px;
    #         width: 180px;
    #     }
    #     </style>
    # """, unsafe_allow_html=True)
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
    selected_countries = st.sidebar.multiselect(
        "Country", options=country_options, default=[])
    selected_ed_levels = st.sidebar.multiselect(
        "Education Level", options=ed_options, default=[])

    filtered_df = apply_global_filters(
        df, selected_countries, selected_ed_levels)
    st.caption(f"**Responses after filtering:** {len(filtered_df):,}")

    # Handy role list for per-chart filters
    distinct_roles = sorted(filtered_df['role'].dropna().unique().tolist())

    # ---------- 3-column layout where the rightmost column is the tall Salary box ----------
    # Left grid is two rows (2 tiles + 2 tiles); right column spans vertically.
    left_col1, left_col2, right_col = st.columns([1.3, 1.1, 1.0], gap="large")

    # === RIGHT COLUMN (spans rows): Salary Distribution by Role ===
    # with right_col:
    #     with st.container():
    #         st.markdown('<div class="tile sticky-right">',
    #                     unsafe_allow_html=True)
    #         # Streamlit layout: subheader left, filters right, chart below
    #         sub_col, filter_col = st.columns([2, 1])
    #         with sub_col:
    #             st.subheader("Salary Distribution by Role")
    #         with filter_col:
    #             selected_roles_salary = st.multiselect(
    #                 "",  # No label
    #                 options=distinct_roles,
    #                 default=[],
    #                 key="salary_roles",
    #                 label_visibility="collapsed"
    #             )
    #             comp_series = filtered_df['comp'].dropna()
    #             if not comp_series.empty:
    #                 comp_min, comp_max = float(
    #                     comp_series.min()), float(comp_series.max())
    #                 salary_range = st.slider(
    #                     "Yearly Compensation Range (USD)",
    #                     min_value=comp_min,
    #                     max_value=comp_max,
    #                     value=(comp_min, comp_max),
    #                     key="salary_range"
    #                 )
    #         # Now show the chart below
    #         if comp_series.empty:
    #             st.info("No compensation data available.")
    #         else:
    #             comp_stats = compute_compensation_stats(
    #                 filtered_df, selected_roles_salary, salary_range)
    #             if comp_stats.empty:
    #                 st.info("No data for chosen roles/range.")
    #             else:
    #                 box_chart = create_box_chart(
    #                     comp_stats, selected_roles_salary)
    #                 st.altair_chart(box_chart, use_container_width=True)
    #         st.markdown('</div>', unsafe_allow_html=True)
    with right_col:
        # sticky container via CSS (optional)
        st.markdown("""
            <style>
            .sticky-right { position: sticky; top: 1rem; }
            </style>
            """, unsafe_allow_html=True)
        # native bordered container (the card)
        with st.container(border=True):
            st.markdown('<div class="sticky-right">', unsafe_allow_html=True)

            sub_col, filter_col = st.columns([2, 1])
            with sub_col:
                st.subheader("Salary Distribution by Role")
            with filter_col:
                selected_roles_salary = st.multiselect(
                    "", options=distinct_roles, default=[],
                    key="salary_roles", label_visibility="collapsed"
                )
                comp_series = filtered_df['comp'].dropna()
                if not comp_series.empty:
                    comp_min, comp_max = float(
                        comp_series.min()), float(comp_series.max())
                    salary_range = st.slider(
                        "Yearly Compensation Range (USD)",
                        min_value=comp_min, max_value=comp_max,
                        value=(comp_min, comp_max), key="salary_range"
                    )

            if comp_series.empty:
                st.info("No compensation data available.")
            else:
                comp_stats = compute_compensation_stats(
                    filtered_df, selected_roles_salary, salary_range
                )
                if comp_stats.empty:
                    st.info("No data for chosen roles/range.")
                else:
                    box_chart = create_box_chart(
                        comp_stats, selected_roles_salary)
                    st.altair_chart(box_chart, use_container_width=True)

            st.markdown('</div>', unsafe_allow_html=True)

    # === LEFT GRID – ROW 1: (A) Salary vs Experience scatter  (B) Job Role Distribution bar ===
    with left_col1:
        # sticky container via CSS (optional)
        st.markdown("""
            <style>
            .sticky-right { position: sticky; top: 1rem; }
            </style>
            """, unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="sticky-right">', unsafe_allow_html=True)
            sub_col, filter_col = st.columns([2, 1])
            with sub_col:
                st.subheader("Compensation vs Experience")
            with filter_col:
                comp_nonnull = filtered_df['comp'].dropna()
                if not comp_nonnull.empty:
                    roles_scatter = st.multiselect(
                        "", distinct_roles, default=[], key="scatter_roles", label_visibility="collapsed")
                    cmin, cmax = float(comp_nonnull.min()), float(
                        comp_nonnull.max())
                    srange = st.slider("Yearly Compensation Range (USD)", min_value=cmin, max_value=cmax, value=(
                        cmin, cmax), key="scatter_comp")
            if comp_nonnull.empty:
                st.info("No compensation data available for current filters.")
            else:
                comp_stats_all = compute_compensation_stats(
                    filtered_df,
                    selected_roles=roles_scatter if 'roles_scatter' in locals() else [],
                    salary_range=srange if 'srange' in locals() else (0, 0)
                )
                scatter = create_scatter_chart(comp_stats_all)
                st.altair_chart(scatter, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

    with left_col2:
        # sticky container via CSS (optional)
        st.markdown("""
            <style>
            .sticky-right { position: sticky; top: 1rem; }
            </style>
            """, unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="sticky-right">', unsafe_allow_html=True)
            sub_col, filter_col = st.columns([2, 1])
            with sub_col:
                st.subheader("Job Role Distribution")
            with filter_col:
                exp_nonnull = filtered_df['work_exp'].dropna()
                if not exp_nonnull.empty:
                    emin, emax = float(exp_nonnull.min()), float(
                        exp_nonnull.max())
                    exp_range = st.slider("Experience Range (years)", min_value=emin, max_value=emax, value=(
                        emin, emax), key="role_exp")
            if exp_nonnull.empty:
                st.info("No experience data available.")
            else:
                role_counts = compute_role_distribution(
                    filtered_df, exp_range if 'exp_range' in locals() else (0, 0))
                bar_roles = create_role_bar_chart(role_counts)
                st.altair_chart(bar_roles, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

    # === LEFT GRID – ROW 2: (C) Worked vs Desired (placeholder)  (D) Job Satisfaction ===
    with left_col1:
        # sticky container via CSS (optional)
        st.markdown("""
            <style>
            .sticky-right { position: sticky; top: 1rem; }
            </style>
            """, unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="sticky-right">', unsafe_allow_html=True)
            sub_col, filter_col = st.columns([2, 1])
            with sub_col:
                st.subheader("Worked With vs Desired Skills")
            with filter_col:
                # keep your existing controls
                skills_type = st.selectbox(
                    "",
                    ['Language', 'Database', 'Web Framework', 'Cloud Platform', 'Dev Environment'],
                    index=0, key="skills_type", label_visibility="collapsed"
                )
                skills_roles = st.multiselect(
                    "",
                    options=distinct_roles,
                    default=[],
                    key="skills_roles",
                    label_visibility="collapsed"
                )

            # build the table from the globally filtered df
            skills_df = compute_skills_pct(
                filtered_df,
                skill_type=skills_type,
                selected_roles=skills_roles
            )

            if skills_df.empty:
                st.info("No data for the selected filters.")
            else:
                chart_title = f"{skills_type}: Worked With vs Want To Work With"
                st.altair_chart(create_skills_diverging_dot_chart(skills_df, chart_title), use_container_width=True)

            st.markdown('</div>', unsafe_allow_html=True)

    with left_col2:
        # sticky container via CSS (optional)
        st.markdown("""
            <style>
            .sticky-right { position: sticky; top: 1rem; }
            </style>
            """, unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="sticky-right">', unsafe_allow_html=True)
            sub_col, filter_col = st.columns([2, 1])
            with sub_col:
                st.subheader("Job Satisfaction by Role")
            with filter_col:
                roles_sat = st.multiselect("", options=distinct_roles, default=[
                ], key="sat_roles", label_visibility="collapsed")
            sat_df = compute_job_satisfaction(
                filtered_df, roles_sat if 'roles_sat' in locals() else [])
            if sat_df.empty:
                st.info("No job satisfaction data for current selection.")
            else:
                sat_chart = create_satisfaction_bar_chart(sat_df)
                st.altair_chart(sat_chart, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()

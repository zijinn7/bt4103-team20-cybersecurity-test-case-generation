
import streamlit as st
import duckdb
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="SO 2025 Dashboard — Languages Only", layout="wide")
st.title("Stack Overflow 2025 — Dashboard (Languages Only)")

PARQUET_DIR = Path("data/parquet")
f_responses = PARQUET_DIR / "responses_clean_2025.parquet"
f_role_skill = PARQUET_DIR / "agg_role_skill_2025.parquet"
f_country_role = PARQUET_DIR / "agg_country_role_2025.parquet"
f_skills_long = PARQUET_DIR / "skills_long_2025.parquet"

# ---------- helpers ----------


def sql_str(s: str) -> str:
    return "'" + str(s).replace("'", "''") + "'"


def sql_list_str(vals) -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return "(NULL)"
    return "(" + ",".join(sql_str(v) for v in vals) + ")"


def ensure_files_exist(paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        st.error("Missing parquet files: " + ", ".join(missing) +
                 "\nRun:  `python etl/build_2025.py` ")
        st.stop()


ensure_files_exist([f_responses, f_role_skill, f_country_role, f_skills_long])

con = duckdb.connect(database=":memory:")

# Distincts for filters
countries = con.execute(
    f"SELECT DISTINCT country FROM read_parquet({sql_str(str(f_responses))}) WHERE country IS NOT NULL ORDER BY 1").df()["country"].tolist()
roles = con.execute(f"SELECT DISTINCT role_raw FROM read_parquet({sql_str(str(f_responses))}) WHERE role_raw IS NOT NULL ORDER BY 1").df()[
    "role_raw"].tolist()
skills_all = con.execute(
    f"SELECT DISTINCT skill FROM read_parquet({sql_str(str(f_skills_long))}) ORDER BY 1").df()["skill"].tolist()

with st.sidebar:
    st.header("Filters")
    f_countries = st.multiselect(
        "Country", countries, default=countries[:5] if len(countries) > 5 else countries)
    f_roles = st.multiselect(
        "Role", roles, default=roles[:6] if len(roles) > 6 else roles)
    f_skills = st.multiselect("Language (optional)", skills_all, default=[])
    debug = st.checkbox("Debug mode", value=False)

# Build common SQL fragments
path_resp = sql_str(str(f_responses))
path_role_skill = sql_str(str(f_role_skill))
path_skills_long = sql_str(str(f_skills_long))

countries_in = sql_list_str(f_countries)
roles_in = sql_list_str(f_roles)

# ---------- KPI ----------
kpi_sql = f"""
SELECT COUNT(*) AS respondents, MEDIAN(salary_usd) AS median_salary
FROM read_parquet({path_resp})
WHERE country IN {countries_in} AND role_raw IN {roles_in}
"""
kpi_df = con.execute(kpi_sql).df()
c1, c2 = st.columns(2)
c1.metric("Respondents (selection)", int(kpi_df.loc[0, "respondents"]))
med_sal = kpi_df.loc[0, "median_salary"]
c2.metric("Median Salary (USD, selection)",
          f"{med_sal:,.0f}" if pd.notnull(med_sal) else "–")

if debug:
    with st.expander("KPI SQL"):
        st.code(kpi_sql, language="sql")
        st.write(kpi_df)

st.markdown("---")


# ---------- Chart 1: Median salary by role ----------
sql1 = f"""
SELECT role_raw AS role, MEDIAN(salary_usd) AS med_salary
FROM read_parquet({path_resp})
WHERE country IN {countries_in} AND role_raw IN {roles_in}
GROUP BY 1
ORDER BY med_salary DESC NULLS LAST
"""
df1 = con.execute(sql1).df()
fig1 = px.bar(df1, x="role", y="med_salary",
              title="Median Salary by Role (2025, selection)")
st.plotly_chart(fig1, use_container_width=True)
if debug:
    with st.expander("Chart 1 SQL"):
        st.code(sql1, language="sql")
        st.write(df1)

# ---------- Chart 2: Role mix by country (stacked %) ----------
sql2 = f"""
WITH base AS (
  SELECT country, role_raw AS role, COUNT(*) AS n
  FROM read_parquet({path_resp})
  WHERE country IN {countries_in} AND role_raw IN {roles_in}
  GROUP BY 1,2
),
totals AS (SELECT country, SUM(n) AS total FROM base GROUP BY 1)
SELECT b.country, b.role, 100.0 * b.n / NULLIF(t.total,0) AS pct
FROM base b JOIN totals t USING(country)
ORDER BY country, pct DESC
"""
df2 = con.execute(sql2).df()
if not df2.empty:
    fig2 = px.bar(df2, x="country", y="pct", color="role",
                  barmode="stack", title="Role Mix by Country (%, 2025, selection)")
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.info("No data for the selected filters (Role Mix).")

if debug:
    with st.expander("Chart 2 SQL"):
        st.code(sql2, language="sql")
        st.write(df2)

# ---------- Chart 3: Top languages (responds to Country & Role) ----------
if f_skills:
    skills_in = sql_list_str([s.lower() for s in f_skills])
    sql3 = f"""
    SELECT LOWER(skill) AS skill, COUNT(*) AS freq
    FROM read_parquet({path_skills_long})
    WHERE country IN {countries_in} AND role_raw IN {roles_in} AND LOWER(skill) IN {skills_in}
    GROUP BY 1
    ORDER BY freq DESC
    """
else:
    sql3 = f"""
    SELECT LOWER(skill) AS skill, COUNT(*) AS freq
    FROM read_parquet({path_skills_long})
    WHERE country IN {countries_in} AND role_raw IN {roles_in}
    GROUP BY 1
    ORDER BY freq DESC
    LIMIT 15
    """
df3 = con.execute(sql3).df()
if not df3.empty:
    fig3 = px.bar(df3, x="skill", y="freq",
                  title="Top Languages (2025, selection)")
    st.plotly_chart(fig3, use_container_width=True)
else:
    st.info("No language data for the selected filters.")

if debug:
    with st.expander("Chart 3 SQL"):
        st.code(sql3, language="sql")
        st.write(df3)

st.caption("This spike uses 2025 data only and treats programming languages as the skill dimension. Use the sidebar to filter; enable Debug to see SQL.")

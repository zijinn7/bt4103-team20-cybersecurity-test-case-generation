
import os
from pathlib import Path
import duckdb
import pandas as pd

RAW_DIR = Path("data/raw")
PARQUET_DIR = Path("data/parquet")
RAW_CSV = None
YEAR_VALUE = 2025

PARQUET_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATES = {
    "respondent_id": ["ResponseId", "Respondent", "Id"],
    "country": ["Country"],
    "devtype": ["DevType", "DeveloperType"],
    "years_code_pro": ["YearsCodePro", "WorkExp"],
    "converted_comp": ["ConvertedCompYearly", "ConvertedComp", "CompTotal", "Salary"],
    "job_sat": ["JobSat", "JobSatisfaction"],
    "languages_worked": ["LanguageHaveWorkedWith", "LanguageWorkedWith", "LanguagesWorkedWith"],
}


def pick_raw_csv():
    if RAW_CSV:
        return RAW_DIR / RAW_CSV
    for f in os.listdir(RAW_DIR):
        if f.endswith(".csv"):
            return RAW_DIR / f
    raise FileNotFoundError("No CSV found in data/raw")


def detect_column(frame, options):
    for col in options:
        for c in frame.columns:
            if c.lower() == col.lower():
                return c
    return None


def main():
    csv_path = pick_raw_csv()
    head = pd.read_csv(csv_path, nrows=100)
    colmap = {k: detect_column(head, v) for k, v in CANDIDATES.items()}
    needed = [c for c in colmap.values() if c]
    df = pd.read_csv(csv_path, usecols=lambda c: c in needed, dtype=str)
    print(f"Loaded {len(df)} rows from {csv_path.name}")
    df_norm = pd.DataFrame({
        "year": YEAR_VALUE,
        "respondent_id": df.get(colmap["respondent_id"], pd.Series(range(len(df)))).astype(str),
        "country": df[colmap["country"]].astype(str),
        "role_raw": df[colmap["devtype"]].astype(str),
        "years_code_pro": pd.to_numeric(df.get(colmap["years_code_pro"]), errors="coerce"),
        "salary_usd": pd.to_numeric(df.get(colmap["converted_comp"]), errors="coerce"),
        "job_sat": pd.to_numeric(df.get(colmap["job_sat"]), errors="coerce"),
        "languages_raw": df[colmap["languages_worked"]].fillna("").astype(str),
    })
    df_norm.loc[df_norm["salary_usd"] <= 0, "salary_usd"] = pd.NA
    df_norm.to_parquet(PARQUET_DIR/"responses_clean_2025.parquet", index=False)
    con = duckdb.connect(database=":memory:")
    con.register("responses", df_norm)
    con.execute("""
        CREATE TABLE skills_long AS
        SELECT year, respondent_id, country, role_raw, years_code_pro, salary_usd, job_sat,
               TRIM(lang) AS skill
        FROM (
          SELECT *, UNNEST(STRING_SPLIT(languages_raw,';')) AS lang FROM responses
        )
        WHERE lang IS NOT NULL AND TRIM(lang)<>''
    """)
    con.execute("""
        CREATE TABLE agg_role_skill AS
        SELECT year, role_raw AS role, lower(skill) AS skill, count(*) AS freq
        FROM skills_long GROUP BY 1,2,3
    """)
    con.execute("""
        CREATE TABLE agg_country_role AS
        SELECT year,country,role_raw AS role, count(*) AS n_responses, median(salary_usd) AS med_salary_usd
        FROM responses GROUP BY 1,2,3
    """)

    def copy_query_to_parquet(con, query_sql: str, out_path: str):
        # Escape single quotes for SQL literal
        safe_path = out_path.replace("'", "''")
        con.execute(f"COPY ({query_sql}) TO '{safe_path}' (FORMAT PARQUET)")

    copy_query_to_parquet(con, "SELECT * FROM skills_long",
                          str(PARQUET_DIR / "skills_long_2025.parquet"))
    copy_query_to_parquet(con, "SELECT * FROM agg_role_skill",
                          str(PARQUET_DIR / "agg_role_skill_2025.parquet"))
    copy_query_to_parquet(con, "SELECT * FROM agg_country_role",
                          str(PARQUET_DIR / "agg_country_role_2025.parquet"))

    # con.execute("COPY (SELECT * FROM skills_long) TO ? (FORMAT PARQUET)",
    #             [str(PARQUET_DIR/"skills_long_2025.parquet")])
    # con.execute("COPY (SELECT * FROM agg_role_skill) TO ? (FORMAT PARQUET)",
    #             [str(PARQUET_DIR/"agg_role_skill_2025.parquet")])
    # con.execute("COPY (SELECT * FROM agg_country_role) TO ? (FORMAT PARQUET)",
    #             [str(PARQUET_DIR/"agg_country_role_2025.parquet")])
    print("✅ ETL finished")


if __name__ == "__main__":
    main()

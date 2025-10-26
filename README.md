## How to run the dashboard

1. create and activate the python virtual environment

```
python3 -m venv .venv
source .venv/bin/activate   # Mac/Linux
.venv\Scripts\activate      # Windows
```

2. install dependencies

```
pip install -r requirements.txt
```

3. run the etl(depreciated)

- Convert the raw CSV survey data into parquet format for faster querying.

```
python etl/build_2025.py
```

- Output parquet files will be saved into data/processed/.

4. Running the Dashboard

- After building the parquet, start the Streamlit dashboard:

```
# streamlit run ui/Dashboard_2025.py
streamlit run one_year_dashboard_duckdb.py
```

- The app will open automatically in your browser (default: http://localhost:8501).You can filter by country and job role.

## Current charts:

1. Respondent statistics (count & median salary)

2. Salary distribution by role

3. Top programming languages (bar chart)

## Note:

- Only 2025 data is used for this prototype.

- Skills are limited to programming languages (LanguageHaveWorkedWith) to test feasibility.

- For multi-year trend dashboards, consistent schema across 2021–2025 needs to be aligned first.

### Project Structure:

bt4103-team20/
│
├── etl/
│ └── build_2025.py # Prepares the 2025 survey dataset into parquet
│
├── data/
│ └── survey_results_public.csv # Raw SO 2025 survey (large file, gitignored)
│
├── ui/
│ └── Dashboard_2025.py # Streamlit dashboard app
│
├── requirements.txt
└── README.md

# Stack Overflow Developer Survey Dashboards

A combined Streamlit app with:

- 2025 Global Landscape (One‑Year)
- Multi‑Year Trends (2020–2025)

Data is loaded from Supabase (Postgres)

## Quick start

1. Create and activate a virtual environment

```
python3 -m venv .venv
source .venv/bin/activate   # macOS/Linux
.venv\Scripts\activate      # Windows
```

2. Install dependencies

```
pip install -r requirements.txt
```

3. Configure Supabase credentials

Option A — .streamlit/secrets.toml (recommended)

```
# create this file locally (not committed)
mkdir -p .streamlit
cat > .streamlit/secrets.toml << 'EOF'
[supabase]
url = "https://<your-project>.supabase.co"
key = "<your-anon-or-service-key>"
EOF
```

Option B — Environment variables

```
export SUPABASE_URL="https://<your-project>.supabase.co"
export SUPABASE_ANON_KEY="<your-anon-or-service-key>"
```

4. Run the combined app

```
streamlit run dashboard/streamlit_app.py
```

The app opens at http://localhost:8501. Use the top “tabs” to switch dashboards.

## Data sources (Supabase)

By default, the dashboards expect these tables:

- One‑Year: stackoverflow_data_cleaned_2025
- Multi‑Year: stackoverflow_data_cleaned_multi_year_exploded

Note:

- Credentials are read from .streamlit/secrets.toml or SUPABASE_URL/SUPABASE_ANON_KEY.

## Current charts

One‑Year (2025 Global Landscape):

- Compensation vs Experience (scatter)
- Job Role Distribution (bar)
- Salary Distribution by Role (IQR box + median)
- Worked With vs Desired Skills (diverging dots)
- Job Satisfaction by Role (lollipop/dot)

Multi‑Year (2020–2025):

- Job Role Trends (line)
- Skills Worked With (line)
- Skills Desired (line)
- Median Salary Trend (IQR box + median)
- Job Satisfaction Over Time (heatmap)
- Methods of Learning Coding (pie chart)

## Performance tips

- Supabase payload:
  - We fetch only needed columns for Multi‑Year to reduce transfer time.
  - Batch size is lowered to avoid PostgREST/Cloudflare timeouts.
- Indexes (run once in Supabase) help when you add server‑side filters:
  - CREATE INDEX idx_my_role_year ON stackoverflow_data_cleaned_multi_year_exploded(role, year);
  - CREATE INDEX idx_my_country_ed ON stackoverflow_data_cleaned_multi_year_exploded(country, ed_level);
  - CREATE INDEX idx_my_comp ON stackoverflow_data_cleaned_multi_year_exploded(comp);
  - ANALYZE stackoverflow_data_cleaned_multi_year_exploded;

If you see “JSON could not be generated” or Cloudflare 5xx:

- Retry; then consider reducing batch size further.
- Limit selected columns or create a filtered VIEW for dashboards.

## Troubleshooting

- “Supabase credentials are not configured”:
  - Ensure .streamlit/secrets.toml exists (see above) or env vars are set.
- Empty charts:
  - Check filters; some selections can filter out all rows.
- Slow initial load:
  - First load caches data. Subsequent loads are faster within the same session.

## Project structure

```
bt4103-team20/
├─ dashboard/
│  ├─ streamlit_app.py              # Combined entrypoint (One-Year + Multi-Year)
│  ├─ one_year_dashboard.py         # 2025 Global Landscape
│  ├─ multi_year_dashboard.py       # 2020–2025 Trends
│  └─ .streamlit/                   # Local Streamlit config & secrets
│     ├─ config.toml
(untracked secrets)
│     └─ secrets.toml
├─ data/
│  ├─ raw/                          # Original survey CSVs
│  │  ├─ multi_year_survey_*.csv
│  │  └─ survey_results_pu*.csv
│  └─ processed/                    # Cleaned / transformed datasets
│     ├─ multi_year_cleaned_*.csv
│     └─ one_year_cleaned_*.csv
├─ .devcontainer/                   # Dev container configuration (optional)
├─ .gitattributes
├─ .gitignore
├─ data_preprocessing.ipynb         # Notebook for cleaning (example)
├─ BT4103_dashboard_*.ipynb         # Additional exploratory notebook(s)
├─ requirements.txt
└─ README.md
```

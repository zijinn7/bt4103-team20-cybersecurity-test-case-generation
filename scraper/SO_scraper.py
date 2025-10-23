#!/usr/bin/env python3
"""
Download Stack Overflow Developer Survey (2021–2025)
→ save ONLY the public results CSV per year (flat files, no folders, no schema).

Outputs:
  ./so_survey_datasets/survey_results_public_<YEAR>.csv
"""

import io
import re
import zipfile
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://survey.stackoverflow.co/"
OUT_DIR = Path("so_survey_datasets")
YEARS = {2021, 2022, 2023, 2024, 2025}
TIMEOUT = 30

RETRY = Retry(
    total=8, connect=3, read=3,
    backoff_factor=1.3,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET", "HEAD"],
    raise_on_status=False,
)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; SO-Survey-Scraper/1.5)",
    "Referer": BASE_URL,
    "Accept": "*/*",
}

def make_session():
    s = requests.Session()
    s.headers.update(HEADERS)
    adapter = HTTPAdapter(max_retries=RETRY)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s

def fetch_home(session: requests.Session) -> str:
    r = session.get(BASE_URL, timeout=TIMEOUT)
    r.raise_for_status()
    return r.text

def parse_year_links(html: str):
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for a in soup.find_all("a"):
        text = a.get_text(strip=True).lower()
        if text.startswith("download full data set"):
            href = (a.get("href") or "").strip()
            if not href:
                continue
            m = re.search(r"\b(20(1[1-9]|2[0-5]))\b", href)
            year = int(m.group(1)) if m else None
            if year is None:
                parent_text = a.find_parent().get_text(" ", strip=True) if a.find_parent() else ""
                m2 = re.search(r"\b(20(1[1-9]|2[0-5]))\b", parent_text)
                if m2:
                    year = int(m2.group(1))
            if year is None or year not in YEARS:
                continue
            abs_url = urljoin(BASE_URL, href)
            links.append((year, abs_url))
    links.sort(key=lambda x: x[0])
    return links

def download_zip_bytes(session: requests.Session, url: str) -> bytes:
    r = session.get(url, timeout=TIMEOUT, stream=True, allow_redirects=True)
    r.raise_for_status()
    chunks = []
    for chunk in r.iter_content(chunk_size=1024 * 64):
        if chunk:
            chunks.append(chunk)
    return b"".join(chunks)

def choose_public_csv_name(zipf: zipfile.ZipFile, year: int) -> str | None:
    """
    Return the member filename to extract for the 'public results' CSV.
    Heuristics across years:
      - exact 'survey_results_public.csv'
      - any file containing 'survey_results_public'
      - fallback: any CSV with 'public' in name (case-insensitive)
    """
    names = [zi.filename for zi in zipf.infolist() if zi.filename.lower().endswith(".csv")]
    lower = [n.lower() for n in names]

    # 1) exact file
    for n, ln in zip(names, lower):
        if ln.endswith("/survey_results_public.csv") or ln == "survey_results_public.csv":
            return n

    # 2) contains survey_results_public
    for n, ln in zip(names, lower):
        if "survey_results_public" in ln:
            return n

    # 3) contains 'public' (avoid schema)
    candidates = [n for n, ln in zip(names, lower) if "public" in ln and "schema" not in ln]
    if candidates:
        # if multiple, prefer shortest basename
        return sorted(candidates, key=lambda x: len(Path(x).name))[0]

    # If nothing matches, warn
    print(f"[warn] No public results CSV detected in {year} ZIP. Found CSVs: {names}")
    return None

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    session = make_session()

    html = fetch_home(session)
    year_links = parse_year_links(html)
    if not year_links:
        raise SystemExit("No dataset links found for 2021–2025.")

    print(f"Found {len(year_links)} dataset links:")
    for y, u in year_links:
        print(f"  {y}: {u}")

    for year, url in year_links:
        out_path = OUT_DIR / f"survey_results_public_{year}.csv"
        if out_path.exists() and out_path.stat().st_size > 0:
            print(f"[skip] {out_path.name} exists.")
            continue

        print(f"[downloading] {year}")
        try:
            zip_bytes = download_zip_bytes(session, url)
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                member_name = choose_public_csv_name(zf, year)
                if not member_name:
                    print(f"[error] Could not find public results CSV for {year}.")
                    continue
                with zf.open(member_name, "r") as src, open(out_path, "wb") as dst:
                    dst.write(src.read())
                print(f"[ok]   {out_path}")
        except requests.HTTPError as e:
            code = e.response.status_code if e.response is not None else "?"
            print(f"[error] HTTP {code} for {year} at {url}")
        except zipfile.BadZipFile:
            print(f"[error] Corrupted ZIP for {year}")
        except Exception as e:
            print(f"[error] {year}: {e}")

if __name__ == "__main__":
    main()

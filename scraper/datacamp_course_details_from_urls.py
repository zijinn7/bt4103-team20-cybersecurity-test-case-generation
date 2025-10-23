import argparse
import re
import time
from typing import Optional, Dict, List

import pandas as pd
from bs4 import BeautifulSoup

from selenium import webdriver
from selenium.webdriver.chrome.options import Options as ChromeOptions
from selenium.webdriver.chrome.service import Service as ChromeService
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException

LEVEL_RE = re.compile(r"\b(Basic|Beginner|Intermediate|Advanced)\b", re.I)
DURATION_RE = re.compile(r"(?:Over\s+)?\d+(?:\s*(?:–|-|to)\s*\d+)?\s*(?:hr|hrs|hour|hours)\b", re.I)

APP_PREFIX = "https://app.datacamp.com"

def make_driver(attach_port: int) -> webdriver.Chrome:
    """Attach to a running Chrome started with --remote-debugging-port."""
    opts = ChromeOptions()
    opts.add_argument("--window-size=1400,900")
    opts.add_experimental_option("debuggerAddress", f"127.0.0.1:{attach_port}")
    service = ChromeService()  # Selenium Manager handles driver compat
    drv = webdriver.Chrome(service=service, options=opts)
    drv.set_page_load_timeout(90)
    drv.implicitly_wait(2)
    return drv

def wait_page_ready(driver: webdriver.Chrome, timeout: int = 30):
    """Wait for the course header/title to exist."""
    WebDriverWait(driver, timeout).until(
        EC.presence_of_element_located((By.CSS_SELECTOR, "h1"))
    )

def text_or_none(el) -> Optional[str]:
    if not el:
        return None
    t = (el.get_text(" ", strip=True) if hasattr(el, "get_text") else str(el)).strip()
    return t or None

def extract_from_json_ld(soup: BeautifulSoup) -> Dict[str, Optional[str]]:
    """Best-effort pull from JSON-LD if present."""
    data = {"title": None, "description": None}
    for tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            import json
            parsed = json.loads(tag.string or tag.text or "{}")
        except Exception:
            continue
        blocks = parsed if isinstance(parsed, list) else [parsed]
        for b in blocks:
            if not isinstance(b, dict):
                continue
            if b.get("@type") == "Course":
                data["title"] = data["title"] or b.get("name")
                # course long description or abstract
                data["description"] = data["description"] or b.get("description") or b.get("abstract")
        if data["title"] or data["description"]:
            break
    return data

def extract_course_details(html: str) -> Dict[str, Optional[str]]:
    soup = BeautifulSoup(html, "lxml")

    # 1) Title (page masthead)
    title = None
    h1 = soup.select_one("h1")
    title = text_or_none(h1)

    # 2) Level and Duration (badges near the header)
    # Try within the header region first (near <h1>)
    header = h1.find_parent() if h1 else soup
    header_text = " ".join(header.stripped_strings) if header else ""
    level = None
    duration = None

    # Tight search near header (badges/labels)
    if header:
        # Find any element in header that contains a level keyword
        el = header.find(string=LEVEL_RE)
        if el:
            m = LEVEL_RE.search(str(el))
            if m: level = m.group(1).title()

        # Duration badge often near header: "4 hr", "3–4 hours"
        el2 = header.find(string=DURATION_RE)
        if el2:
            m2 = DURATION_RE.search(str(el2))
            if m2: duration = m2.group(0)

    # Fallback: whole page text
    if not level:
        m = LEVEL_RE.search(soup.get_text(" ", strip=True))
        if m: level = m.group(1).title()
    if not duration:
        m2 = DURATION_RE.search(soup.get_text(" ", strip=True))
        if m2: duration = m2.group(0)

    # 3) Full Description: prefer the "Description" section content
    description_full = None
    # Look for heading "Description" and take its following content block
    desc_hdr = None
    for tag in soup.find_all(["h2", "h3"]):
        t = (tag.get_text(" ", strip=True) or "").strip().lower()
        if t == "description":
            desc_hdr = tag
            break
    if desc_hdr:
        # collect sibling paragraphs until next section heading
        parts: List[str] = []
        sib = desc_hdr.find_next_sibling()
        hops = 0
        while sib and hops < 12:
            # stop if we hit another major heading
            if sib.name in ("h2", "h3"):
                break
            # grab text from paragraphs and text blocks
            if sib.name in ("p", "div", "section", "article"):
                txt = " ".join(sib.stripped_strings)
                if txt:
                    parts.append(txt)
            sib = sib.find_next_sibling()
            hops += 1
        if parts:
            description_full = " ".join(parts).strip()

    # Fallback to JSON-LD description if section not found
    if not description_full or len(description_full) < 40:
        jd = extract_from_json_ld(soup)
        if jd.get("description"):
            description_full = jd["description"].strip()

    # Fallback title from JSON-LD if missing
    if (not title or len(title) < 2):
        jd = extract_from_json_ld(soup)
        if jd.get("title"):
            title = jd["title"].strip()

    return {
        "title": title,
        "level": level,
        "duration": duration,
        "description_full": description_full
    }

def main():
    parser = argparse.ArgumentParser(description="Enrich DataCamp course rows by visiting each course URL (attach-only).")
    parser.add_argument("--attach", type=int, required=True, help="Port of Chrome launched with --remote-debugging-port.")
    parser.add_argument("--in", dest="in_csv", type=str, required=True, help="Input CSV containing at least a 'url' column.")
    parser.add_argument("--out", dest="out_csv", type=str, default="datacamp_course_details.csv", help="Output CSV path.")
    parser.add_argument("--start", type=int, default=0, help="Start index (for resume).")
    parser.add_argument("--limit", type=int, default=None, help="Max rows to process (for testing).")
    args = parser.parse_args()

    # Load URLs from your CSV
    raw = pd.read_csv(args.in_csv)
    if "url" not in raw.columns:
        raise SystemExit("Input CSV must contain a 'url' column.")

    # Keep unique URLs, preserve order
    seen = set()
    urls = []
    for u in raw["url"].astype(str):
        if isinstance(u, str) and u.startswith(("http://", "https://")) and u not in seen:
            seen.add(u)
            urls.append(u)

    # Apply start/limit
    end = None if args.limit is None else args.start + args.limit
    urls = urls[args.start:end]

    print(f"Total URLs to process: {len(urls)} (from index {args.start})")

    driver = make_driver(args.attach)

    results = []
    try:
        for i, url in enumerate(urls, start=args.start):
            try:
                driver.get(url)
                # Wait for title to render
                wait_page_ready(driver, timeout=45)
                # Give badges/description a moment (React)
                time.sleep(0.6)

                details = extract_course_details(driver.page_source)
                details["url"] = url
                results.append(details)

                if (i - args.start + 1) % 25 == 0:
                    print(f"[{i - args.start + 1}/{len(urls)}] last: {details['title']}")
            except TimeoutException:
                print(f"[WARN] Timeout on {url}")
                results.append({"title": None, "level": None, "duration": None,
                                "description_full": None, "url": url})
            except WebDriverException as e:
                print(f"[WARN] Driver error on {url}: {e}")
                results.append({"title": None, "level": None, "duration": None,
                                "description_full": None, "url": url})
    finally:
        driver.quit()

    # Save CSV
    df = pd.DataFrame(results, columns=["title", "level", "duration", "description_full", "url"])
    # Normalize whitespace
    for c in ["title", "level", "duration", "description_full"]:
        df[c] = df[c].astype(str).str.replace(r"\s+", " ", regex=True).str.strip().replace({"None": ""})
    df.to_csv(args.out_csv, index=False)
    print(f"Saved {len(df)} rows to {args.out_csv}")

if __name__ == "__main__":
    main()

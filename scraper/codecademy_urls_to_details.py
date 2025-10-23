import argparse, re, time, random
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

# Heuristics for Codecademy pages
LEVEL_RE    = re.compile(r"\b(Beginner(?:\s+friendly)?|Intermediate|Advanced)\b", re.I)
DURATION_RE = re.compile(r"(?:Approx\.?\s*)?\d+(?:\s*(?:–|-|to)\s*\d+)?\s*(?:hour|hours|hr|hrs|week|weeks|month|months)\b", re.I)
THROTTLE_RE = re.compile(r"Too many requests|Please try again|temporarily unavailable", re.I)

def make_driver(attach_port: Optional[int], headless: bool) -> webdriver.Chrome:
    opts = ChromeOptions()
    if headless and not attach_port:
        opts.add_argument("--headless=new")
    opts.add_argument("--window-size=1400,900")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    if attach_port:
        opts.add_experimental_option("debuggerAddress", f"127.0.0.1:{attach_port}")
    service = ChromeService()  # Selenium Manager fetches a matching driver
    drv = webdriver.Chrome(service=service, options=opts)
    drv.set_page_load_timeout(90)
    drv.implicitly_wait(2)
    return drv

def wait_ready(driver: webdriver.Chrome, timeout: int = 40):
    WebDriverWait(driver, timeout).until(
        EC.presence_of_element_located((By.CSS_SELECTOR, "h1, main, body"))
    )

def text_or_none(el) -> Optional[str]:
    if not el: return None
    try:
        t = el.get_text(" ", strip=True)
    except Exception:
        t = str(el)
    t = (t or "").strip()
    return t or None

def extract_json_ld(soup: BeautifulSoup) -> Dict[str, Optional[str]]:
    out = {"title": None, "description": None, "duration": None, "level": None}
    for tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            import json
            data = json.loads(tag.string or tag.text or "{}")
        except Exception:
            continue
        blocks = data if isinstance(data, list) else [data]
        for b in blocks:
            if not isinstance(b, dict): continue
            if (b.get("@type") or "").lower() == "course":
                out["title"] = out["title"] or b.get("name")
                out["description"] = out["description"] or b.get("description") or b.get("abstract")
                tr = b.get("timeRequired")
                if tr and not out["duration"]:
                    # simple PTxxH/PTxxM -> human
                    m = re.match(r"^P(?:\d+Y)?(?:\d+M)?(?:\d+W)?(?:\d+D)?T(?:(\d+)H)?(?:(\d+)M)?", tr or "", re.I)
                    if m:
                        if m.group(1): out["duration"] = f"{int(m.group(1))} hours"
                        elif m.group(2): out["duration"] = f"{int(m.group(2))} minutes"
                lvl = b.get("educationalLevel")
                if isinstance(lvl, str) and not out["level"]:
                    out["level"] = lvl
        if any(out.values()):
            break
    return out

def extract_fields(html: str) -> Dict[str, Optional[str]]:
    soup = BeautifulSoup(html, "lxml")

    # Rate-limit banner short-circuit
    alltext = soup.get_text(" ", strip=True)
    if THROTTLE_RE.search(alltext):
        raise RuntimeError("rate_limited")

    jd = extract_json_ld(soup)

    # Title
    title = jd.get("title") or text_or_none(soup.select_one("h1")) \
            or text_or_none(soup.select_one("meta[property='og:title']"))

    # Level
    level = jd.get("level")
    if not level:
        m = LEVEL_RE.search(alltext)
        if m:
            level = m.group(1)
            if level.lower().startswith("beginner"):
                level = "Beginner"

    # Duration
    duration = jd.get("duration")
    if not duration:
        m = DURATION_RE.search(alltext)
        if m: duration = m.group(0)

    # Full description (prefer About/Description section)
    description_full = None
    for hdr in soup.find_all(["h2", "h3"]):
        t = (hdr.get_text(" ", strip=True) or "").strip().lower()
        if t in {"about this course", "about the course", "course description", "description", "about"}:
            parts: List[str] = []
            sib = hdr.find_next_sibling()
            hops = 0
            while sib and hops < 20:
                if sib.name in ("h2", "h3"): break
                if sib.name in ("p", "div", "section", "article", "ul"):
                    txt2 = " ".join(sib.stripped_strings)
                    if txt2: parts.append(txt2)
                sib = sib.find_next_sibling(); hops += 1
            if parts:
                description_full = " ".join(parts).strip()
                break
    if not description_full or len(description_full) < 40:
        description_full = jd.get("description") or text_or_none(soup.select_one("meta[name='description']"))

    return {
        "title": title or "",
        "level": (level or "").strip(),
        "duration": (duration or "").strip(),
        "description_full": (description_full or "").strip(),
    }

def main():
    p = argparse.ArgumentParser(description="Iterate Codecademy URLs and output a fresh details CSV.")
    p.add_argument("--in", dest="in_csv", required=True, help="Input CSV containing a 'url' column.")
    p.add_argument("--out", dest="out_csv", required=True, help="Output CSV path.")
    p.add_argument("--attach", type=int, default=None, help="Attach to Chrome on this --remote-debugging-port.")
    p.add_argument("--headless", action="store_true", help="Run headless (ignored when attaching).")
    p.add_argument("--sleep-min", type=float, default=0.8, help="Min delay between pages.")
    p.add_argument("--sleep-max", type=float, default=1.8, help="Max delay between pages.")
    p.add_argument("--retries", type=int, default=3, help="Retries per URL on timeout/throttle.")
    args = p.parse_args()

    df_in = pd.read_csv(args.in_csv)
    if "url" not in df_in.columns:
        raise SystemExit("Input CSV must contain a 'url' column.")
    urls = [str(u).strip() for u in df_in["url"].tolist() if isinstance(u, str) and u.startswith(("http://", "https://"))]
    if not urls:
        raise SystemExit("No valid URLs found in 'url' column.")

    driver = make_driver(attach_port=args.attach, headless=args.headless)
    rows = []

    try:
        for i, url in enumerate(urls, 1):
            # polite baseline delay
            time.sleep(random.uniform(args.sleep_min, args.sleep_max))

            attempt = 0
            while True:
                try:
                    driver.get(url)
                    wait_ready(driver, timeout=40)
                    time.sleep(0.3)  # small settle for dynamic bits
                    fields = extract_fields(driver.page_source)
                    fields["url"] = url
                    rows.append(fields)
                    break
                except RuntimeError as e:
                    # throttle banner; simple backoff
                    attempt += 1
                    if attempt > args.retries:
                        rows.append({"title":"", "level":"", "duration":"", "description_full":"", "url": url})
                        break
                    time.sleep(min(30, 2 ** attempt * 2))  # 2,4,8,16…
                except (TimeoutException, WebDriverException):
                    attempt += 1
                    if attempt > args.retries:
                        rows.append({"title":"", "level":"", "duration":"", "description_full":"", "url": url})
                        break
                    time.sleep(min(20, 2 ** attempt))       # 2,4,8,16…

            if i % 25 == 0:
                print(f"[{i}/{len(urls)}] last: {rows[-1].get('title','')}")

    finally:
        try: driver.quit()
        except Exception: pass

    out_df = pd.DataFrame(rows, columns=["title","level","duration","description_full","url"])
    # tidy whitespace
    for c in ["title","level","duration","description_full"]:
        out_df[c] = out_df[c].astype(str).str.replace(r"\s+", " ", regex=True).str.strip().replace({"None": ""})
    out_df.to_csv(args.out_csv, index=False)
    print(f"Saved {len(out_df)} rows to {args.out_csv}")

if __name__ == "__main__":
    main()

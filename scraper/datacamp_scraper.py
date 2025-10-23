import argparse
import random
import re
import time
from typing import List, Dict, Optional, Set

import pandas as pd
from bs4 import BeautifulSoup

from selenium import webdriver
from selenium.webdriver.chrome.options import Options as ChromeOptions
from selenium.webdriver.chrome.service import Service as ChromeService
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException, WebDriverException

APP_URL = "https://app.datacamp.com/learn/courses"
DEFAULT_OUT = "datacamp_courses_all.csv"

def jitter(a=0.25, b=0.6):
    time.sleep(random.uniform(a, b))

def make_driver(attach_port: int) -> webdriver.Chrome:
    opts = ChromeOptions()
    opts.add_argument("--window-size=1400,900")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--lang=en-US")
    opts.add_experimental_option("debuggerAddress", f"127.0.0.1:{attach_port}")
    service = ChromeService()  # Selenium Manager fetches the driver
    driver = webdriver.Chrome(service=service, options=opts)
    driver.set_page_load_timeout(90)
    driver.implicitly_wait(2)
    return driver

def open_visible_tab(driver: webdriver.Chrome, url: str):
    # Open a new tab so you can see the automation clearly.
    driver.switch_to.new_window('tab')
    driver.get("about:blank")
    driver.get(url)

def wait_for_course_grid(driver: webdriver.Chrome, timeout: int = 45):
    WebDriverWait(driver, timeout).until(
        EC.presence_of_element_located((By.CSS_SELECTOR, "a[href^='/learn/courses/']"))
    )

def js_count_cards(driver: webdriver.Chrome) -> int:
    try:
        return driver.execute_script(
            "return document.querySelectorAll('a[href^=\"/learn/courses/\"]').length;"
        )
    except WebDriverException:
        return 0

def get_scroll_container(driver: webdriver.Chrome):
    """
    Return the element we should scroll: window (None) or a specific container element.
    Heuristic: walk up from the grid and pick the tallest scrollable ancestor.
    """
    script = r"""
    (function(){
      const anchors = document.querySelectorAll('a[href^="/learn/courses/"]');
      const grid = anchors.length ? anchors[0] : null;
      if (!grid) return null;
      let el = grid;
      let best = null; let bestScore = 0;
      function isScrollable(e){
        const s = getComputedStyle(e);
        if (!s) return false;
        const oy = s.overflowY;
        return (oy === 'auto' || oy === 'scroll') && e.scrollHeight > e.clientHeight + 20;
      }
      while (el) {
        if (isScrollable(el)) {
          const score = el.scrollHeight; // prefer tallest
          if (score > bestScore) { best = el; bestScore = score; }
        }
        el = el.parentElement;
      }
      return best || document.scrollingElement || document.body;
    })();
    """
    try:
        return driver.execute_script(script)
    except WebDriverException:
        return None

def scroll_step(driver: webdriver.Chrome, container, pixels: int = 700):
    if container:
        driver.execute_script("arguments[0].scrollBy(0, arguments[1]);", container, pixels)
    else:
        driver.execute_script("window.scrollBy(0, arguments[0]);", pixels)

def try_click_load_more(driver: webdriver.Chrome) -> bool:
    selectors = [
        "//button[normalize-space()='Load more' or contains(., 'Load more')]",
        "button[aria-label='Load more']",
        "button[data-testid='load-more']",
    ]
    for sel in selectors:
        try:
            if sel.startswith("//"):
                btn = driver.find_element(By.XPATH, sel)
            else:
                btn = driver.find_element(By.CSS_SELECTOR, sel)
            if btn and not btn.get_attribute("disabled"):
                driver.execute_script("arguments[0].scrollIntoView({block:'center'});", btn)
                jitter(0.1, 0.25)
                btn.click()
                return True
        except NoSuchElementException:
            continue
        except Exception:
            continue
    return False

def visibly_expand_all(driver: webdriver.Chrome, expect_min: int = 400):
    """
    Visibly scrolls the page/container and clicks Load more when present
    until the visible card count plateaus.
    """
    container = get_scroll_container(driver)
    # small focus to ensure keys/scroll land
    try:
        driver.find_element(By.CSS_SELECTOR, "body").click()
    except Exception:
        pass

    stable_cycles = 0
    last_count = -1
    tick = 0

    while True:
        # page-down style scrolling bursts
        for _ in range(6):
            scroll_step(driver, container, pixels=800)
            jitter(0.15, 0.35)

        clicked = try_click_load_more(driver)
        if clicked:
            jitter(0.4, 0.8)

        # measure progress
        curr = js_count_cards(driver)
        tick += 1
        if tick % 3 == 0:
            print(f"[expand] visible cards: {curr}")

        if curr > last_count:
            stable_cycles = 0
        else:
            stable_cycles += 1

        # stop after 3 no-growth checks (with plenty of scroll in between)
        if stable_cycles >= 3:
            # If suspiciously small, do a last deep scroll to absolute bottom
            for _ in range(12):
                scroll_step(driver, container, pixels=1200)
                jitter(0.1, 0.2)
            final = js_count_cards(driver)
            print(f"[expand] final count: {final}")
            break

        last_count = curr

def extract_cards_clean(html: str) -> List[Dict]:
    soup = BeautifulSoup(html, "lxml")
    out: List[Dict] = []
    seen: Set[str] = set()

    for a in soup.select("a[href^='/learn/courses/']"):
        href = a.get("href", "")
        if not href.startswith("/learn/courses/"):
            continue
        url = "https://app.datacamp.com" + href.split("?")[0]
        if url in seen:
            continue

        h = a.find(["h3", "h2"])
        title = (h.get_text(" ", strip=True) if h else a.get_text(" ", strip=True)).strip()
        if not title:
            continue

        # find nearest card container with a <p> for description
        card = a
        for _ in range(6):
            if card is None:
                break
            if card.find("p"):
                break
            card = card.parent

        desc = None
        if card:
            p = card.find("p")
            if p:
                desc = p.get_text(" ", strip=True).strip() or None

        duration = None
        if card:
            text = " ".join(card.stripped_strings)
            m = re.search(r"(?:Over\s+)?\d+(?:\s*(?:–|-|to)\s*\d+)?\s*hour[s]?", text, flags=re.I)
            if m:
                duration = m.group(0)
        if not duration and card and card.parent:
            text2 = " ".join(card.parent.stripped_strings)
            m2 = re.search(r"(?:Over\s+)?\d+(?:\s*(?:–|-|to)\s*\d+)?\s*hour[s]?", text2, flags=re.I)
            if m2:
                duration = m2.group(0)

        seen.add(url)
        out.append({
            "title": title or None,
            "short_description": desc or None,
            "duration_text": duration or None,
            "url": url
        })
    return out

def main():
    ap = argparse.ArgumentParser(description="Attach to Chrome, visibly scroll & load all DataCamp course cards, export CSV.")
    ap.add_argument("--attach", type=int, required=True, help="Port of Chrome started with --remote-debugging-port.")
    ap.add_argument("--out", type=str, default=DEFAULT_OUT, help="CSV output file.")
    args = ap.parse_args()

    driver = make_driver(attach_port=args.attach)
    try:
        open_visible_tab(driver, APP_URL)
        wait_for_course_grid(driver)
        jitter()

        print("Expanding (you should SEE scrolling and occasional clicks)…")
        visibly_expand_all(driver)

        total = js_count_cards(driver)
        print(f"Visible course cards detected: {total}")

        rows = extract_cards_clean(driver.page_source)

        # de-dup by URL
        seen, final = set(), []
        for r in rows:
            if r["url"] in seen:
                continue
            seen.add(r["url"])
            final.append(r)

        df = pd.DataFrame(final, columns=["title", "short_description", "duration_text", "url"])
        for c in ["title", "short_description", "duration_text"]:
            df[c] = df[c].fillna("").str.strip()
        df.to_csv(args.out, index=False)
        print(f"Saved {len(df)} rows to {args.out}")
    finally:
        driver.quit()

if __name__ == "__main__":
    main()

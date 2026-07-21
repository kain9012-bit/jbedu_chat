from __future__ import annotations

import json
import re
from pathlib import Path

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

URL = "https://www.jbstatecouncil.jeonbuk.kr/jbassem/contents/legionCount"
OUT = Path("output/debug/legion")
REGIONS = [
    "전주시", "군산시", "익산시", "정읍시", "남원시", "김제시", "완주군",
    "진안군", "무주군", "장수군", "임실군", "순창군", "고창군", "부안군", "비례대표",
]


def safe_name(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z가-힣._-]+", "_", value).strip("_") or "item"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    responses: list[dict] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            locale="ko-KR",
            viewport={"width": 1600, "height": 1200},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
            ),
        )
        page = context.new_page()

        def record_response(response):
            try:
                req = response.request
                if req.resource_type not in {"xhr", "fetch", "document"}:
                    return
                item = {
                    "url": response.url,
                    "status": response.status,
                    "resource_type": req.resource_type,
                    "method": req.method,
                    "post_data": req.post_data,
                    "content_type": response.headers.get("content-type", ""),
                }
                try:
                    text = response.text()
                    if len(text) <= 2_000_000:
                        item["text"] = text
                except Exception as exc:
                    item["text_error"] = str(exc)
                responses.append(item)
            except Exception:
                pass

        page.on("response", record_response)
        response = page.goto(URL, wait_until="domcontentloaded", timeout=120_000)
        print("status", response.status if response else None, flush=True)
        try:
            page.wait_for_load_state("networkidle", timeout=45_000)
        except PlaywrightTimeoutError:
            pass
        page.wait_for_timeout(5000)

        (OUT / "initial.html").write_text(page.content(), encoding="utf-8")
        (OUT / "initial.txt").write_text(page.locator("body").inner_text(), encoding="utf-8")
        page.screenshot(path=str(OUT / "initial.png"), full_page=True)

        elements = page.evaluate(
            """() => [...document.querySelectorAll('body *')].map((el, i) => ({
              i,
              tag: el.tagName,
              text: (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim().slice(0, 500),
              id: el.id || '',
              cls: el.className && typeof el.className === 'string' ? el.className : '',
              href: el.href || '',
              onclick: el.getAttribute && (el.getAttribute('onclick') || ''),
              title: el.getAttribute && (el.getAttribute('title') || ''),
              alt: el.getAttribute && (el.getAttribute('alt') || ''),
              data: el.getAttributeNames ? Object.fromEntries(el.getAttributeNames().filter(a => a.startsWith('data-')).map(a => [a, el.getAttribute(a)])) : {},
              outer: (el.outerHTML || '').slice(0, 1500),
            })).filter(x => x.onclick || x.href || Object.keys(x.data).length || x.text.match(/전주시|군산시|익산시|정읍시|남원시|김제시|완주군|진안군|무주군|장수군|임실군|순창군|고창군|부안군|비례대표|선거구/))"""
        )
        (OUT / "elements.json").write_text(json.dumps(elements, ensure_ascii=False, indent=2), encoding="utf-8")

        snapshots: list[dict] = []
        for region in REGIONS:
            clicked = False
            attempts: list[str] = []
            locators = [
                page.get_by_text(region, exact=True),
                page.locator(f"[title='{region}']"),
                page.locator(f"[alt*='{region}']"),
                page.locator(f"[data-region='{region}']"),
                page.locator(f"[data-name='{region}']"),
            ]
            for loc in locators:
                try:
                    count = loc.count()
                except Exception:
                    count = 0
                for i in range(min(count, 12)):
                    item = loc.nth(i)
                    try:
                        attempts.append((item.evaluate("el => el.outerHTML") or "")[:500])
                        item.click(timeout=4000, force=True)
                        page.wait_for_timeout(1200)
                        clicked = True
                        break
                    except Exception as exc:
                        attempts.append(f"ERROR: {exc}")
                if clicked:
                    break

            if not clicked:
                try:
                    clicked = page.evaluate(
                        """region => {
                          const norm = s => (s || '').replace(/\\s+/g, ' ').trim();
                          const all = [...document.querySelectorAll('body *')];
                          const el = all.find(x => norm(x.innerText || x.textContent) === region || (x.getAttribute('title') || '') === region || (x.getAttribute('alt') || '').includes(region));
                          if (!el) return false;
                          el.dispatchEvent(new MouseEvent('click', {bubbles:true, cancelable:true, view:window}));
                          return true;
                        }""",
                        region,
                    )
                    page.wait_for_timeout(1200)
                except Exception as exc:
                    attempts.append(f"JS ERROR: {exc}")

            body_text = page.locator("body").inner_text()
            html = page.content()
            name = safe_name(region)
            (OUT / f"{name}.txt").write_text(body_text, encoding="utf-8")
            (OUT / f"{name}.html").write_text(html, encoding="utf-8")
            page.screenshot(path=str(OUT / f"{name}.png"), full_page=True)
            snapshots.append({
                "region": region,
                "clicked": clicked,
                "attempts": attempts,
                "body_text": body_text,
            })
            try:
                page.keyboard.press("Escape")
                page.wait_for_timeout(300)
            except Exception:
                pass

        (OUT / "snapshots.json").write_text(json.dumps(snapshots, ensure_ascii=False, indent=2), encoding="utf-8")
        (OUT / "responses.json").write_text(json.dumps(responses, ensure_ascii=False, indent=2), encoding="utf-8")
        browser.close()


if __name__ == "__main__":
    main()

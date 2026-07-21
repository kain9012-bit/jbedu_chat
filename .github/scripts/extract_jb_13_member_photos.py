from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from urllib.parse import urljoin, urlparse

from PIL import Image
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

PAGE_URLS = [
    "https://www.jbstatecouncil.jeonbuk.kr/jbassem/contents/pepleCount",
    "https://www.jbstatecouncil.jeonbuk.kr/jbenglish/contents/memberIntro",
]

MEMBERS = [
    "김희수", "이병도", "박정규", "진형석", "정종복", "장연국", "송재영", "박형배",
    "남관우", "서난이", "이명연", "김남규", "노경만", "강태창", "김동구", "나종대",
    "한준희", "김우민", "최종오", "조은희", "김경진", "한정수", "김대중", "임승식",
    "염영선", "윤지홍", "임종명", "김주택", "김영자", "윤수봉", "권요안", "전용태",
    "유송열", "장정복", "장승필", "김성수", "김정강", "김창현", "윤해아", "박수형",
    "강정희", "박병철", "이인숙", "김나영",
]

OUTPUT_DIR = Path("output")
PHOTO_DIR = OUTPUT_DIR / "photos"
ZIP_PATH = OUTPUT_DIR / "제13대_전북특별자치도의회_의원사진.zip"
DEBUG_DIR = OUTPUT_DIR / "debug"

URL_RE = re.compile(r"https?://[^\"')\\\s]+|/[^\"')\\\s]+", re.I)
CSS_URL_RE = re.compile(r"url\([\"']?([^\"')]+)", re.I)


def clean_url(raw: str, base_url: str) -> str | None:
    if not raw:
        return None
    raw = raw.strip().strip('"\'')
    if raw.startswith("data:") or raw.startswith("blob:") or raw.startswith("javascript:"):
        return None
    if raw.startswith("//"):
        raw = "https:" + raw
    elif raw.startswith("/"):
        raw = urljoin(base_url, raw)
    elif not raw.startswith(("http://", "https://")):
        raw = urljoin(base_url, raw)
    return raw


def image_like(url: str) -> bool:
    lower = url.lower()
    return (
        "memberpicture" in lower
        or "member_picture" in lower
        or "memberphoto" in lower
        or "lawmaker" in lower
        or re.search(r"\.(?:png|jpe?g|webp|gif)(?:\?|$)", lower) is not None
    )


def collect_dom_records(page, page_index: int) -> list[dict]:
    script = r"""
    ({members, pageIndex}) => {
      const norm = s => (s || '').replace(/\s+/g, ' ').trim();
      const abs = u => {
        try { return new URL(u, document.baseURI).href; } catch (_) { return ''; }
      };
      const cssUrls = value => {
        if (!value || value === 'none') return [];
        const out = [];
        const re = /url\(["']?([^"')]+)["']?\)/g;
        let m;
        while ((m = re.exec(value)) !== null) out.push(abs(m[1]));
        return out;
      };
      const elementUrls = el => {
        const out = [];
        if (el.currentSrc) out.push(abs(el.currentSrc));
        if (el.src) out.push(abs(el.src));
        for (const a of ['src','data-src','data-original','data-lazy','data-url','href','poster']) {
          const v = el.getAttribute && el.getAttribute(a);
          if (v) out.push(abs(v));
        }
        if (el.getAttribute) {
          for (const a of el.getAttributeNames()) {
            const v = el.getAttribute(a) || '';
            if (/memberPicture|\.(png|jpe?g|webp|gif)/i.test(v)) {
              const matches = v.match(/https?:\/\/[^"')\s]+|\/[^"')\s]+/g) || [];
              for (const u of matches) out.push(abs(u));
            }
          }
        }
        const cs = getComputedStyle(el);
        out.push(...cssUrls(cs.backgroundImage));
        out.push(...cssUrls(getComputedStyle(el, '::before').backgroundImage));
        out.push(...cssUrls(getComputedStyle(el, '::after').backgroundImage));
        return [...new Set(out.filter(Boolean))];
      };
      const findName = el => {
        let cur = el;
        for (let level = 0; cur && level < 12; level++, cur = cur.parentElement) {
          const text = norm(cur.innerText || cur.textContent || '');
          const hits = members.filter(n => text.includes(n));
          if (hits.length === 1) return {name: hits[0], context: text.slice(0, 1200), level};
        }
        return {name: '', context: '', level: 99};
      };
      const all = [...document.querySelectorAll('body *')];
      const records = [];
      all.forEach((el, idx) => {
        for (const url of elementUrls(el)) {
          if (!/memberPicture|member_picture|memberphoto|lawmaker|\.(png|jpe?g|webp|gif)(\?|$)/i.test(url)) continue;
          const found = findName(el);
          records.push({
            pageIndex,
            domIndex: idx,
            tag: el.tagName,
            name: found.name,
            level: found.level,
            url,
            alt: el.getAttribute ? (el.getAttribute('alt') || '') : '',
            context: found.context,
            outer: (el.outerHTML || '').slice(0, 1500),
          });
        }
      });

      // A second pass starts from each exact member-name element and searches its nearest card.
      for (const name of members) {
        const nameEls = all.filter(el => {
          const t = norm(el.innerText || el.textContent || '');
          return t === name || (t.includes(name) && t.length <= name.length + 12);
        });
        for (const nameEl of nameEls.slice(0, 10)) {
          let cur = nameEl;
          for (let level = 0; cur && level < 10; level++, cur = cur.parentElement) {
            const descendants = [cur, ...cur.querySelectorAll('*')];
            const urls = [];
            for (const d of descendants) urls.push(...elementUrls(d));
            const uniq = [...new Set(urls.filter(Boolean))];
            const likely = uniq.filter(u => /memberPicture|member_picture|memberphoto|lawmaker/i.test(u));
            const pool = likely.length ? likely : uniq.filter(u => /\.(png|jpe?g|webp|gif)(\?|$)/i.test(u));
            if (pool.length) {
              pool.forEach(url => records.push({
                pageIndex,
                domIndex: all.indexOf(nameEl),
                tag: nameEl.tagName,
                name,
                level,
                url,
                alt: nameEl.getAttribute ? (nameEl.getAttribute('alt') || '') : '',
                context: norm(cur.innerText || cur.textContent || '').slice(0, 1200),
                outer: (cur.outerHTML || '').slice(0, 1500),
              }));
              break;
            }
          }
        }
      }
      return records;
    }
    """
    return page.evaluate(script, {"members": MEMBERS, "pageIndex": page_index})


def resource_urls(page) -> list[str]:
    return page.evaluate(
        """() => performance.getEntriesByType('resource').map(e => e.name).filter(Boolean)"""
    )


def wait_and_scroll(page) -> None:
    try:
        page.wait_for_load_state("networkidle", timeout=45_000)
    except PlaywrightTimeoutError:
        pass
    page.wait_for_timeout(4_000)
    last_height = 0
    for _ in range(18):
        height = page.evaluate("document.body.scrollHeight")
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        page.wait_for_timeout(450)
        if height == last_height:
            break
        last_height = height
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(2_000)


def score_record(record: dict) -> tuple[int, int, int]:
    url = record["url"].lower()
    score = 0
    if "memberpicture" in url:
        score += 100
    if "fileupload" in url:
        score += 30
    if any(x in url for x in ("photo-none", "noimage", "no_image", "default")):
        score -= 500
    if record.get("name"):
        score += 50
    score -= min(record.get("level", 99), 20)
    return score, -record.get("pageIndex", 99), -record.get("domIndex", 10**9)


def content_extension(content_type: str, url: str) -> str:
    ct = (content_type or "").lower()
    if "png" in ct:
        return ".png"
    if "jpeg" in ct or "jpg" in ct:
        return ".jpg"
    if "webp" in ct:
        return ".webp"
    if "gif" in ct:
        return ".gif"
    suffix = Path(urlparse(url).path).suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        return ".jpg" if suffix == ".jpeg" else suffix
    return ".img"


def download_image(request_context, url: str) -> tuple[bytes, str, tuple[int, int]]:
    response = request_context.get(
        url,
        timeout=60_000,
        headers={
            "Referer": PAGE_URLS[0],
            "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
        },
    )
    if not response.ok:
        raise RuntimeError(f"HTTP {response.status} for {url}")
    body = response.body()
    if len(body) < 2_000:
        raise RuntimeError(f"Image too small ({len(body)} bytes): {url}")
    try:
        with Image.open(io.BytesIO(body)) as im:
            im.verify()
        with Image.open(io.BytesIO(body)) as im:
            size = im.size
    except Exception as exc:
        raise RuntimeError(f"Invalid image {url}: {exc}") from exc
    if size[0] < 120 or size[1] < 120:
        raise RuntimeError(f"Portrait dimensions too small {size}: {url}")
    return body, response.headers.get("content-type", ""), size


def main() -> None:
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    PHOTO_DIR.mkdir(parents=True)
    DEBUG_DIR.mkdir(parents=True)

    all_records: list[dict] = []
    all_resources: list[dict] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            locale="ko-KR",
            viewport={"width": 1440, "height": 1000},
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
            ),
        )
        page = context.new_page()

        for page_index, url in enumerate(PAGE_URLS):
            print(f"Loading {url}", flush=True)
            response = page.goto(url, wait_until="domcontentloaded", timeout=120_000)
            print(f"Status: {response.status if response else 'n/a'}", flush=True)
            wait_and_scroll(page)
            page.screenshot(path=str(DEBUG_DIR / f"page_{page_index}.png"), full_page=True)
            (DEBUG_DIR / f"page_{page_index}.html").write_text(page.content(), encoding="utf-8")
            records = collect_dom_records(page, page_index)
            all_records.extend(records)
            resources = resource_urls(page)
            all_resources.append({"page": url, "resources": resources})
            print(f"DOM image candidates: {len(records)}", flush=True)

        # Normalize and remove obvious UI assets.
        normalized: list[dict] = []
        seen = set()
        for rec in all_records:
            url = clean_url(rec.get("url", ""), PAGE_URLS[rec.get("pageIndex", 0)])
            if not url or not image_like(url):
                continue
            lower = url.lower()
            if any(token in lower for token in (
                "/images/common/", "sns_", "share_icon", "logo", "wa_", "favicon",
                "photo-none", "noimage", "no_image", "loading", "blank.gif",
            )):
                continue
            rec = dict(rec)
            rec["url"] = url
            key = (rec.get("name", ""), url)
            if key in seen:
                continue
            seen.add(key)
            normalized.append(rec)

        (DEBUG_DIR / "dom_candidates.json").write_text(
            json.dumps(normalized, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (DEBUG_DIR / "resources.json").write_text(
            json.dumps(all_resources, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        by_name: dict[str, list[dict]] = defaultdict(list)
        unnamed: list[dict] = []
        for rec in normalized:
            if rec.get("name") in MEMBERS:
                by_name[rec["name"]].append(rec)
            elif "memberpicture" in rec["url"].lower():
                unnamed.append(rec)

        selected: dict[str, dict] = {}
        for name in MEMBERS:
            candidates = sorted(by_name.get(name, []), key=score_record, reverse=True)
            if candidates:
                selected[name] = candidates[0]

        missing = [name for name in MEMBERS if name not in selected]
        print(f"Mapped portraits: {len(selected)}; missing: {missing}", flush=True)

        # Fallback: if the page exposed one portrait resource per member but name-card mapping failed,
        # assign the remaining resources in DOM order to the remaining official page order.
        if missing:
            ordered_unnamed = []
            used_urls = {r["url"] for r in selected.values()}
            for rec in sorted(unnamed, key=lambda r: (r.get("pageIndex", 99), r.get("domIndex", 10**9))):
                if rec["url"] not in used_urls and rec["url"] not in {x["url"] for x in ordered_unnamed}:
                    ordered_unnamed.append(rec)
            if len(ordered_unnamed) == len(missing):
                for name, rec in zip(missing, ordered_unnamed):
                    selected[name] = rec
                missing = []

        if missing:
            print("Candidate summary by member:", flush=True)
            for name in MEMBERS:
                print(name, [r["url"] for r in by_name.get(name, [])], flush=True)
            raise RuntimeError(f"Could not map all 44 portraits. Missing: {missing}")

        manifest = []
        hashes: dict[str, str] = {}
        for idx, name in enumerate(MEMBERS, start=1):
            rec = selected[name]
            body, content_type, size = download_image(context.request, rec["url"])
            digest = hashlib.sha256(body).hexdigest()
            if digest in hashes:
                raise RuntimeError(f"Duplicate portrait image for {name} and {hashes[digest]}")
            hashes[digest] = name
            ext = content_extension(content_type, rec["url"])
            if ext == ".img":
                with Image.open(io.BytesIO(body)) as im:
                    fmt = (im.format or "PNG").lower()
                ext = ".jpg" if fmt in {"jpeg", "jpg"} else f".{fmt}"
            filename = f"{name}{ext}"
            path = PHOTO_DIR / filename
            path.write_bytes(body)
            manifest.append({
                "order": idx,
                "name": name,
                "filename": filename,
                "source_url": rec["url"],
                "size": size,
                "sha256": digest,
            })
            print(f"Saved {idx:02d}/44 {filename} {size[0]}x{size[1]}", flush=True)

        if len(list(PHOTO_DIR.iterdir())) != 44:
            raise RuntimeError("Output directory does not contain exactly 44 images")

        with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for item in manifest:
                path = PHOTO_DIR / item["filename"]
                zf.write(path, arcname=item["filename"])

        (DEBUG_DIR / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Created {ZIP_PATH} with 44 verified portraits", flush=True)
        browser.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        raise

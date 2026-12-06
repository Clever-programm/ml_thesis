"""Сбор небольшого датасета фотографий зданий с Wikimedia Commons.

Поиск идёт через API Commons с паузами, чтобы не упираться в ограничение частоты.
Архив удерживается не тяжелее 25 МБ и лежит в репозитории.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

UA = "SamGTUCoursework/1.0 (architectural style dataset; educational; local)"
API = "https://commons.wikimedia.org/w/api.php"
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "architectural_styles"
ZIP_PATH = ROOT / "datasets" / "architectural_styles.zip"

QUERIES: dict[str, list[str]] = {
    "gothic": [
        "gothic cathedral exterior facade",
        "gothic church exterior stone",
    ],
    "baroque": [
        "baroque church facade exterior",
        "baroque palace exterior architecture",
    ],
    "neoclassical": [
        "neoclassical building facade columns",
        "neoclassical palace exterior",
    ],
    "art_nouveau": [
        "art nouveau house facade",
        "art nouveau building exterior",
    ],
    "constructivism": [
        "constructivist building exterior architecture",
        "constructivism architecture building",
    ],
    "brutalism": [
        "brutalist building exterior concrete",
        "brutalist architecture facade",
    ],
}

RU_LABELS = {
    "gothic": "готика",
    "baroque": "барокко",
    "neoclassical": "классицизм",
    "art_nouveau": "модерн",
    "constructivism": "конструктивизм",
    "brutalism": "брутализм",
}

SKIP_WORDS = (
    "plan",
    "map",
    "icon",
    "logo",
    "flag",
    "diagram",
    "drawing",
    "blueprint",
    "coat_of_arms",
    "coat of arms",
    "postcard",
    "stamp",
    "painting",
    "engraving",
    "portrait",
    "interior",
    "floor_plan",
    "furniture",
    "ceiling",
    "sculpture",
    "statue",
    "people",
    "person",
    "svg",
    "gif",
)


def api_get(params: dict) -> dict:
    params = dict(params)
    params["format"] = "json"
    url = API + "?" + urllib.parse.urlencode(params)
    delay = 2.0
    for _ in range(6):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code != 429:
                raise
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("Commons API отклонил запросы с кодом 429")


def search_files(query: str, limit: int) -> list[str]:
    titles: list[str] = []
    offset = 0
    while len(titles) < limit:
        data = api_get(
            {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srnamespace": "6",
                "srlimit": "50",
                "sroffset": str(offset),
            }
        )
        batch = data.get("query", {}).get("search", [])
        if not batch:
            break
        for item in batch:
            titles.append(item["title"])
        offset += len(batch)
        if "continue" not in data:
            break
        time.sleep(0.4)
    return titles[:limit]


def image_urls(titles: list[str]) -> list[dict]:
    rows: list[dict] = []
    for start in range(0, len(titles), 20):
        chunk = titles[start : start + 20]
        data = api_get(
            {
                "action": "query",
                "prop": "imageinfo",
                "titles": "|".join(chunk),
                "iiprop": "url|mime|size",
                "iiurlwidth": "480",
            }
        )
        for page in data.get("query", {}).get("pages", {}).values():
            info = (page.get("imageinfo") or [None])[0]
            if not info:
                continue
            if info.get("mime") not in {"image/jpeg", "image/png", "image/webp"}:
                continue
            title = page.get("title", "")
            if any(word in title.lower() for word in SKIP_WORDS):
                continue
            thumb = info.get("thumburl")
            if not thumb:
                continue
            rows.append({"title": title, "url": thumb})
        time.sleep(0.4)
    return rows


def download_image(url: str) -> Image.Image | None:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    raw = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=40) as response:
                raw = response.read()
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            return None
        except Exception:
            return None
    if raw is None:
        return None
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except Exception:
        return None
    if image.mode != "RGB":
        image = image.convert("RGB")
    width, height = image.size
    if min(width, height) < 140:
        return None
    if max(width / height, height / width) > 2.6:
        return None
    longest = max(width, height)
    if longest > 320:
        scale = 320 / longest
        image = image.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.Resampling.LANCZOS)
    return image


def save_class(name: str, queries: list[str], per_class: int) -> list[dict]:
    dest = RAW_DIR / name
    if dest.exists():
        for old in dest.glob("*.jpg"):
            old.unlink()
    dest.mkdir(parents=True, exist_ok=True)
    titles: list[str] = []
    seen: set[str] = set()
    print(f"{name}: поиск", flush=True)
    for query in queries:
        print(f"  запрос: {query}", flush=True)
        for title in search_files(query, per_class * 2):
            if title not in seen:
                seen.add(title)
                titles.append(title)
    print(f"{name}: кандидатов {len(titles)}", flush=True)
    saved: list[dict] = []
    hashes: set[str] = set()
    for row in image_urls(titles):
        if len(saved) >= per_class:
            break
        image = download_image(row["url"])
        if image is None:
            continue
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=68, optimize=True)
        digest = hashlib.sha256(buffer.getvalue()).hexdigest()
        if digest in hashes:
            continue
        hashes.add(digest)
        filename = f"{len(saved):03d}.jpg"
        (dest / filename).write_bytes(buffer.getvalue())
        saved.append({"file": f"{name}/{filename}", "source_title": row["title"], "source_url": row["url"]})
        time.sleep(0.35)
    print(f"{name}: итог {len(saved)}", flush=True)
    return saved


def build_zip() -> None:
    ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(RAW_DIR.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(RAW_DIR).as_posix())
    size_mb = ZIP_PATH.stat().st_size / 1024 / 1024
    print(f"архив {ZIP_PATH.name}: {size_mb:.2f} МБ", flush=True)
    if size_mb > 25:
        raise SystemExit("Архив больше 25 МБ, уменьшите число снимков или качество JPEG.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Собрать датасет архитектурных стилей")
    parser.add_argument("--per-class", type=int, default=80)
    args = parser.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"source": "Wikimedia Commons", "labels_ru": RU_LABELS, "classes": {}}
    for name, queries in QUERIES.items():
        manifest["classes"][name] = {
            "label_ru": RU_LABELS[name],
            "queries": queries,
            "images": save_class(name, queries, args.per_class),
        }
    (RAW_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    build_zip()


if __name__ == "__main__":
    main()

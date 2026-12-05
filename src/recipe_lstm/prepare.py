"""Готовит короткие рецепты из открытого набора corbt/all-recipes.

Берётся упорядоченный префикс обучающего разбиения: сначала отбрасываются рецепты
без явных шагов, затем сохраняются первые limit подходящих. Порядок датасета
фиксирует выборку, поэтому повторный запуск даёт тот же файл.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "datasets" / "recipes_subset.jsonl"

TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\s\w]", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return [part.lower() for part in TOKEN.findall(text)]


def parse_recipe(text: str) -> dict | None:
    if "Ingredients:" not in text or "Directions:" not in text:
        return None
    title, rest = text.split("\n", 1)
    title = title.strip()
    if not title or len(title) > 80:
        return None
    try:
        ingredient_block, direction_block = rest.split("Directions:", 1)
    except ValueError:
        return None
    ingredient_block = ingredient_block.split("Ingredients:", 1)[-1]
    ingredients = [line.strip("- ").strip() for line in ingredient_block.splitlines() if line.strip().startswith("-")]
    steps = [line.strip("- ").strip() for line in direction_block.splitlines() if line.strip().startswith("-")]
    if not (3 <= len(steps) <= 8 and 3 <= len(ingredients) <= 12):
        return None
    words = tokenize(title) + tokenize(" ".join(ingredients)) + tokenize(" ".join(steps))
    if not (40 <= len(words) <= 120):
        return None
    letters = [ch for ch in text.lower() if ch.isalpha()]
    if not letters or sum(ch.isascii() for ch in letters) / len(letters) < 0.9:
        return None
    return {"title": title, "ingredients": ingredients, "steps": steps}


def main() -> None:
    parser = argparse.ArgumentParser(description="Скачать и отфильтровать короткие рецепты")
    parser.add_argument("--limit", type=int, default=20000)
    args = parser.parse_args()
    from datasets import load_dataset

    stream = load_dataset("corbt/all-recipes", split="train", streaming=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    seen = 0
    with OUT_PATH.open("w", encoding="utf-8") as handle:
        for row in stream:
            seen += 1
            parsed = parse_recipe(row["input"])
            if parsed is None:
                continue
            parsed["source_index"] = seen - 1
            handle.write(json.dumps(parsed, ensure_ascii=False) + "\n")
            kept += 1
            if kept % 2000 == 0:
                print(f"отобрано {kept}, просмотрено {seen}")
            if kept >= args.limit:
                break
    print(f"сохранено {kept} рецептов из {seen} просмотренных в {OUT_PATH}")


if __name__ == "__main__":
    main()

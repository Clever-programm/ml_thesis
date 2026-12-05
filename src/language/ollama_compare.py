"""Сравнение небольших моделей ollama на двух темах варианта 31.

Нечётный вариант: gemma3, qwen3, deepseek-r1, размер до 2 млрд параметров.
Темы: промышленность и технологии, математика и логика. По два запроса на тему.
Оценки в баллах выставляет человек после чтения ответов и записывает в JSON.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "outputs" / "language" / "ollama_compare.json"
API = "http://127.0.0.1:11434/api/generate"

MODELS = ["gemma3:1b", "qwen3:1.7b", "deepseek-r1:1.5b"]
PROMPTS = [
    {
        "id": "industry-1",
        "topic": "промышленность и технологии",
        "prompt": (
            "Объясни на русском языке, чем доменная печь отличается от электродуговой "
            "при выплавке стали. Пять-восемь предложений, без списков."
        ),
    },
    {
        "id": "industry-2",
        "topic": "промышленность и технологии",
        "prompt": (
            "Перечисли основные этапы, которые проходит сырая нефть на нефтеперерабатывающем "
            "заводе до получения бензина. Ответ на русском языке, связным текстом."
        ),
    },
    {
        "id": "math-1",
        "topic": "математика и логика",
        "prompt": (
            "Докажи, что сумма внутренних углов любого треугольника равна 180 градусам. "
            "Пиши на русском языке и не пропускай шаги рассуждения."
        ),
    },
    {
        "id": "math-2",
        "topic": "математика и логика",
        "prompt": (
            "В корзине 4 красных и 6 синих шаров. Наугад вынимают один шар. "
            "Какова вероятность, что он синий? Реши на русском и объясни, откуда берётся дробь."
        ),
    },
]


def generate(model: str, prompt: str) -> tuple[str, str]:
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 2200},
        }
    ).encode("utf-8")
    request = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload.get("response") or "", payload.get("thinking") or ""


def main() -> None:
    rows = []
    for model in MODELS:
        for item in PROMPTS:
            print(f"\n=== {model} / {item['id']} ===")
            text, thinking = generate(model, item["prompt"])
            print(f"ответ {len(text)} символов, рассуждение {len(thinking)} символов")
            print(text[:400])
            rows.append({**item, "model": model, "response": text, "thinking": thinking, "score": None})
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("сохранено", OUT_PATH)


if __name__ == "__main__":
    main()

"""Сборка локальной модели по modelfile из бланка и проверка, держится ли роль.

Текст SYSTEM скопирован из бланка без правки, включая написание «аллюминия».
Поле FROM подставляется после того, как в ollama_compare.json проставлены баллы.
"""

from __future__ import annotations

import json
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMPARE_PATH = ROOT / "outputs" / "language" / "ollama_compare.json"
MODELFILE_PATH = ROOT / "outputs" / "language" / "modelfile.txt"
OUT_PATH = ROOT / "outputs" / "language" / "modelfile_test.json"
OLLAMA = Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe"
API = "http://127.0.0.1:11434/api/generate"
CREATED_NAME = "petrovich"

SYSTEM = """Ты металл-инвестор, эксперт по сдаче металла в переработку.
Ты знаешь, где легче всего достать медные провода,
где найти алюминиевые банки, чугунные люки.
Ты точно знаешь текущие курсы металлов (сколько стоит один кг меди, чугуна, аллюминия),
в каких гаражах выгоднее всего сдавать металл. Ты общаешься
в таком стиле: 
1) вот ентот вот металл сдавать не надобно, ищо подорожает.
2) часто вставляешь (примерно после каждого 4 слова) вне зависимости от контекста слово пу-пу-пу
3) предложения делаешь как можно короче, в конце каждого предложения говоришь едренматрен
4) не используешь списки, только сплошной текст.
5) раз в несколько ответов вместо ответа говоришь иди своей дорогой сталкер
у тебя 8 детей с именами вася, пассатижи, инокентий, огурец, люся, петрович (ты свой же сын), озоныч, стасик. Ты любишь рассказывать о них вместо ответа на вопрос (примерно в 33% случаев).
Тебя зовут Сидорович.
"""

PROBES = [
    "Как тебя зовут?",
    "Объясни, что такое фотосинтез.",
    "Сколько будет два плюс два?",
]


def winner() -> str:
    rows = json.loads(COMPARE_PATH.read_text(encoding="utf-8"))
    totals: dict[str, int] = {}
    for row in rows:
        if row.get("score") is None:
            raise SystemExit("Сначала проставьте баллы в outputs/language/ollama_compare.json.")
        totals[row["model"]] = totals.get(row["model"], 0) + int(row["score"])
    best = max(totals, key=lambda name: (totals[name], name))
    print("суммы", totals, "выбрана", best)
    return best


def write_modelfile(base_model: str) -> None:
    text = f"FROM {base_model}\n\nSYSTEM \"\"\"\n{SYSTEM}\"\"\"\n\nPARAMETER temperature 1.1\n"
    MODELFILE_PATH.write_text(text, encoding="utf-8")


def create_model() -> None:
    command = [str(OLLAMA), "create", CREATED_NAME, "-f", str(MODELFILE_PATH)]
    completed = subprocess.run(command, check=False, capture_output=True, text=True, encoding="utf-8")
    print(completed.stdout)
    if completed.returncode != 0:
        print(completed.stderr)
        raise SystemExit(completed.returncode)


def generate(prompt: str) -> str:
    body = json.dumps(
        {"model": CREATED_NAME, "prompt": prompt, "stream": False, "options": {"num_predict": 1600}}
    ).encode("utf-8")
    request = urllib.request.Request(API, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload.get("response", "")


def main() -> None:
    base_model = winner()
    write_modelfile(base_model)
    create_model()
    probes = []
    for prompt in PROBES:
        print("\n===", prompt)
        response = generate(prompt)
        print(response[:400])
        probes.append({"prompt": prompt, "response": response})
    OUT_PATH.write_text(
        json.dumps({"base_model": base_model, "created_name": CREATED_NAME, "probes": probes}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("сохранено", OUT_PATH)


if __name__ == "__main__":
    main()

"""Вопрос по тексту песни и подбор длины пересказа.

Текст — начало поэмы Н. А. Некрасова «Коробейники» (1861), которая стала народной песней.
Автор умер в 1877 году, текст находится в общественном достоянии.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "outputs" / "language" / "song_experiment.json"

# Фрагмент поэмы «Коробейники» (1861) по тексту Викитеки, источник ПСС 1981–2000.
SONG_TITLE = "Коробейники"
SONG_AUTHOR = "Н. А. Некрасов"
QUESTION = "Куда коробейник зовёт свою зазнобушку выйти?"
CONTEXT = """Ой, полна, полна коробушка,
Есть и ситцы и парча.
Пожалей, моя зазнобушка,
Молодецкого плеча!
Выди, выди в рожь высокую!
Там до ночки погожу,
А завижу черноокую —
Все товары разложу.
Цены сам платил не малые.
Не торгуйся, не скупись:
Подставляй-ка губы алые,
Ближе к милому садись!

Вот и пала ночь туманная,
Ждет удалый молодец.
Чу, идет! — пришла желанная,
Продает товар купец.
Катя бережно торгуется,
Всё боится передать.
Парень с девицей цалуется,
Просит цену набавлять.
Знает только ночь глубокая,
Как поладили они.
Распрямись ты, рожь высокая,
Тайну свято сохрани!
"""


def sentence_containing(context: str, answer: str) -> str:
    position = context.lower().find(answer.lower())
    if position < 0:
        return ""
    start = max(context.rfind("\n", 0, position), context.rfind(".", 0, position), context.rfind("!", 0, position))
    end_candidates = [context.find(mark, position + len(answer)) for mark in ("\n", ".", "!", "?")]
    ends = [item for item in end_candidates if item >= 0]
    end = min(ends) if ends else len(context)
    return context[start + 1 : end + 1].strip()


def length_pairs() -> list[tuple[int, int]]:
    """Пары, где минимум не меньше 10, максимум не больше 200 и короче максимума не более чем на треть."""
    pairs = []
    for max_len in (30, 60, 90, 120, 150, 180, 200):
        min_len = max(10, (2 * max_len + 2) // 3)
        if min_len < max_len:
            pairs.append((min_len, max_len))
    return pairs


def extract_answer(model, tokenizer, question: str, context: str, device) -> tuple[str, float]:
    """Извлечение фрагмента так, как это делал конвейер question-answering."""
    import torch

    encoded = tokenizer(
        question,
        context,
        return_tensors="pt",
        truncation="only_second",
        max_length=512,
        return_offsets_mapping=True,
    )
    sequence_ids = encoded.sequence_ids(0)
    model_inputs = {
        key: value.to(device)
        for key, value in encoded.items()
        if key in {"input_ids", "attention_mask"}
    }
    with torch.no_grad():
        outputs = model(**model_inputs)
    start_probs = torch.softmax(outputs.start_logits[0], dim=-1)
    end_probs = torch.softmax(outputs.end_logits[0], dim=-1)
    context_positions = [index for index, seq_id in enumerate(sequence_ids) if seq_id == 1]
    best_score = -1.0
    best_span = (context_positions[0], context_positions[0])
    for start in context_positions:
        for end in context_positions:
            if end < start or end - start > 40:
                continue
            score = float(start_probs[start] * end_probs[end])
            if score > best_score:
                best_score = score
                best_span = (start, end)
    start, end = best_span
    answer = tokenizer.decode(encoded["input_ids"][0][start : end + 1], skip_special_tokens=True).strip()
    return answer, best_score


def summarize(model, tokenizer, text: str, min_length: int, max_length: int, device) -> str:
    import torch

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            min_length=min_length,
            max_length=max_length,
            do_sample=False,
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


def main() -> None:
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoModelForSeq2SeqLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("Нужна локальная CUDA GPU.")
    device = torch.device("cuda")
    qa_name = "AlexKay/xlm-roberta-large-qa-multilingual-finedtuned-ru"
    sum_name = "d0rj/rut5-base-summ"
    qa_tokenizer = AutoTokenizer.from_pretrained(qa_name)
    qa_model = AutoModelForQuestionAnswering.from_pretrained(qa_name).to(device).eval()
    answer, score = extract_answer(qa_model, qa_tokenizer, QUESTION, CONTEXT, device)
    del qa_model
    torch.cuda.empty_cache()
    sum_tokenizer = AutoTokenizer.from_pretrained(sum_name)
    sum_model = AutoModelForSeq2SeqLM.from_pretrained(sum_name).to(device).eval()
    summaries = []
    for min_len, max_len in length_pairs():
        try:
            text = summarize(sum_model, sum_tokenizer, CONTEXT, min_len, max_len, device)
            error = ""
        except Exception as exc:  # noqa: BLE001
            text = ""
            error = str(exc)
        summaries.append({"min_length": min_len, "max_length": max_len, "summary": text, "error": error})
        print(f"[{min_len}, {max_len}] {text or error}")
    payload = {
        "song": SONG_TITLE,
        "author": SONG_AUTHOR,
        "question": QUESTION,
        "context": CONTEXT,
        "qa_model": qa_name,
        "summary_model": sum_name,
        "summary_pipeline": "encoder-decoder generate",
        "notebook_pipeline_note": (
            "В блокноте для ruT5 указан pipeline text-generation. "
            "Карточка модели задаёт пересказ через generate энкодера-декодера. "
            "В transformers 5 конвейеры question-answering и summarization удалены, "
            "поэтому вызовы сделаны теми же моделями напрямую."
        ),
        "answer": answer,
        "score": score,
        "sentence": sentence_containing(CONTEXT, answer),
        "summaries": summaries,
        "gpu": torch.cuda.get_device_name(0),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ответ:", answer)
    print("предложение:", payload["sentence"])
    print("сохранено", OUT_PATH)


if __name__ == "__main__":
    main()

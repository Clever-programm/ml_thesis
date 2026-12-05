"""Генерация шагов рецепта по названию и списку ингредиентов."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.recipe_lstm.model import RecipeLSTM
from src.recipe_lstm.prepare import tokenize

ROOT = Path(__file__).resolve().parents[2]
WEIGHT_PATH = ROOT / "weights" / "recipe" / "recipe_lstm.pt"
OUT_PATH = ROOT / "outputs" / "recipe" / "generations.json"


def prompt_tokens(title: str, ingredients: list[str]) -> list[str]:
    tokens = ["<bos>", "<title>", *tokenize(title)]
    for ingredient in ingredients:
        tokens.extend(["<ing>", *tokenize(ingredient)])
    tokens.append("<step>")
    return tokens


@torch.no_grad()
def generate(model, vocab, itos, title: str, ingredients: list[str], device, temperature: float, max_new: int) -> str:
    model.eval()
    ids = [vocab.get(token, vocab["<unk>"]) for token in prompt_tokens(title, ingredients)]
    hidden = None
    tokens = torch.tensor([ids], dtype=torch.long, device=device)
    logits, hidden = model(tokens)
    next_id = sample(logits[0, -1], temperature)
    produced = [itos[next_id]]
    for _ in range(max_new - 1):
        if produced[-1] == "<eos>":
            break
        current = torch.tensor([[next_id]], dtype=torch.long, device=device)
        logits, hidden = model(current, hidden)
        next_id = sample(logits[0, -1], temperature)
        produced.append(itos[next_id])
    return detokenize(produced)


def sample(logits: torch.Tensor, temperature: float) -> int:
    if temperature <= 0:
        return int(logits.argmax())
    probs = torch.softmax(logits / temperature, dim=-1)
    return int(torch.multinomial(probs, 1))


def detokenize(tokens: list[str]) -> str:
    # Запрос уже заканчивается меткой первого шага, поэтому нумерация начинается сразу.
    parts: list[str] = ["1. "]
    step_no = 1
    for token in tokens:
        if token == "<eos>":
            break
        if token == "<step>":
            step_no += 1
            parts.append(f"\n{step_no}. ")
            continue
        if token in {"<pad>", "<bos>", "<title>", "<ing>", "<unk>"}:
            continue
        if not parts:
            parts.append(token)
        elif token in {",", ".", "!", "?", ";", ":"}:
            parts.append(token)
        else:
            parts.append(" " + token)
    return "".join(parts).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Сгенерировать шаги рецепта")
    parser.add_argument("--title", default="")
    parser.add_argument("--ingredients", nargs="*", default=[])
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-new", type=int, default=80)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Нужна локальная CUDA GPU.")
    device = torch.device("cuda")
    checkpoint = torch.load(WEIGHT_PATH, map_location=device, weights_only=False)
    config = checkpoint["config"]
    vocab = checkpoint["vocab"]
    model = RecipeLSTM(
        len(vocab),
        config["emb_dim"],
        config["hidden_dim"],
        config["num_layers"],
        config["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    prompts = []
    if args.title:
        prompts.append({"title": args.title, "ingredients": args.ingredients})
    else:
        prompts = [
            {"title": "tomato omelette", "ingredients": ["2 eggs", "1 tomato", "salt", "butter"]},
            {"title": "garlic pasta", "ingredients": ["spaghetti", "garlic", "olive oil", "salt"]},
            {"title": "cucumber salad", "ingredients": ["cucumber", "sour cream", "dill", "salt"]},
        ]
    torch.manual_seed(31)
    rows = []
    for prompt in prompts:
        text = generate(model, vocab, checkpoint["itos"], prompt["title"], prompt["ingredients"], device, args.temperature, args.max_new)
        row = {**prompt, "temperature": args.temperature, "generation": text}
        rows.append(row)
        print("\n" + prompt["title"])
        print(text)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

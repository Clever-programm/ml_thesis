"""Обучение RecipeLSTM на локальной CUDA GPU."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.recipe_lstm.model import RecipeLSTM
from src.recipe_lstm.prepare import tokenize

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "datasets" / "recipes_subset.jsonl"
OUT_DIR = ROOT / "outputs" / "recipe"
WEIGHT_PATH = ROOT / "weights" / "recipe" / "recipe_lstm.pt"
SEED = 31
SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>", "<title>", "<ing>", "<step>"]


def require_gpu() -> torch.device:
    if not torch.cuda.is_available():
        raise SystemExit("Нужна локальная CUDA GPU. Обучение на CPU и в облаке не используется.")
    print("GPU:", torch.cuda.get_device_name(0))
    return torch.device("cuda")


def encode_recipe(row: dict) -> list[str]:
    tokens = ["<bos>", "<title>", *tokenize(row["title"])]
    for ingredient in row["ingredients"]:
        tokens.extend(["<ing>", *tokenize(ingredient)])
    for step in row["steps"]:
        tokens.extend(["<step>", *tokenize(step)])
    tokens.append("<eos>")
    return tokens


def load_rows() -> list[dict]:
    if not DATA_PATH.exists():
        raise SystemExit("Нет datasets/recipes_subset.jsonl. Сначала: python -m src.recipe_lstm.prepare")
    rows = []
    with DATA_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    return rows


def build_vocab(token_rows: list[list[str]], min_freq: int, max_size: int) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for tokens in token_rows:
        counts.update(token for token in tokens if token not in SPECIALS)
    words = [word for word, count in counts.most_common() if count >= min_freq]
    words = words[: max_size - len(SPECIALS)]
    vocab = {token: index for index, token in enumerate(SPECIALS)}
    for word in words:
        vocab[word] = len(vocab)
    return vocab


class SequenceDataset(Dataset):
    def __init__(self, sequences: list[list[int]]):
        self.sequences = sequences

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int):
        ids = self.sequences[index]
        x = torch.tensor(ids[:-1], dtype=torch.long)
        y = torch.tensor(ids[1:], dtype=torch.long)
        return x, y


def pad_batch(batch):
    xs, ys = zip(*batch)
    pad = 0
    x = nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=pad)
    y = nn.utils.rnn.pad_sequence(ys, batch_first=True, padding_value=pad)
    return x, y


def run_epoch(model, loader, optimizer, loss_fn, device) -> tuple[float, int]:
    train = optimizer is not None
    model.train(train)
    total_loss = 0.0
    tokens = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        counted = int((y != 0).sum())
        if train:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        total_loss += float(loss.item()) * counted
        tokens += counted
    mean = total_loss / max(tokens, 1)
    return mean, tokens


def save_curves(history: dict, path: Path) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(7, 4))
    epochs = range(1, len(history["loss"]) + 1)
    ax.plot(epochs, history["loss"], label="На обучающей")
    ax.plot(epochs, history["val_loss"], label="На проверочной")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Кросс-энтропия")
    ax.set_title("Обучение модели рецептов")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучить LSTM генерации кулинарных шагов")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--emb", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    device = require_gpu()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rows = load_rows()
    rng = random.Random(SEED)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    val_count = max(1, int(round(len(rows) * 0.1)))
    val_ids = set(indices[:val_count])
    train_rows = [rows[i] for i in indices if i not in val_ids]
    val_rows = [rows[i] for i in indices if i in val_ids]
    train_tokens = [encode_recipe(row)[: args.seq_len + 1] for row in train_rows]
    val_tokens = [encode_recipe(row)[: args.seq_len + 1] for row in val_rows]
    vocab = build_vocab(train_tokens, min_freq=2, max_size=12000)
    unk = vocab["<unk>"]

    def numerical(tokens: list[str]) -> list[int]:
        ids = [vocab.get(token, unk) for token in tokens]
        if len(ids) < 8:
            return []
        return ids[: args.seq_len + 1]

    train_seq = [item for item in (numerical(tokens) for tokens in train_tokens) if item]
    val_seq = [item for item in (numerical(tokens) for tokens in val_tokens) if item]
    loader_rng = torch.Generator()
    loader_rng.manual_seed(SEED)
    train_loader = DataLoader(
        SequenceDataset(train_seq),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=pad_batch,
        generator=loader_rng,
    )
    val_loader = DataLoader(SequenceDataset(val_seq), batch_size=args.batch_size, shuffle=False, collate_fn=pad_batch)
    model = RecipeLSTM(len(vocab), args.emb, args.hidden, args.layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)
    history = {"loss": [], "val_loss": [], "perplexity": [], "val_perplexity": []}
    best_state = None
    best_val = float("inf")
    rises = 0
    previous = None
    for epoch in range(args.epochs):
        train_loss, _ = run_epoch(model, train_loader, optimizer, loss_fn, device)
        with torch.no_grad():
            val_loss, _ = run_epoch(model, val_loader, None, loss_fn, device)
        history["loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["perplexity"].append(math.exp(min(train_loss, 20)))
        history["val_perplexity"].append(math.exp(min(val_loss, 20)))
        if val_loss < best_val:
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            rises = 0
        elif previous is not None and val_loss > previous:
            rises += 1
        previous = val_loss
        print(
            f"эпоха {epoch + 1:02d}  loss {train_loss:.4f}  ppl {history['perplexity'][-1]:.2f}  "
            f"val_loss {val_loss:.4f}  val_ppl {history['val_perplexity'][-1]:.2f}"
        )
        if rises >= 3 and epoch >= 4:
            print("остановка: проверочные потери растут три эпохи подряд")
            break
    model.load_state_dict(best_state)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHT_PATH.parent.mkdir(parents=True, exist_ok=True)
    itos = [""] * len(vocab)
    for token, index in vocab.items():
        itos[index] = token
    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocab": vocab,
            "itos": itos,
            "config": {
                "emb_dim": args.emb,
                "hidden_dim": args.hidden,
                "num_layers": args.layers,
                "dropout": 0.3,
                "seq_len": args.seq_len,
            },
        },
        WEIGHT_PATH,
    )
    save_curves(history, OUT_DIR / "loss_curve.png")
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    metrics = {
        "gpu": torch.cuda.get_device_name(0),
        "seed": SEED,
        "dataset": "corbt/all-recipes",
        "recipes_total": len(rows),
        "train_recipes": len(train_seq),
        "val_recipes": len(val_seq),
        "vocab_size": len(vocab),
        "emb_dim": args.emb,
        "hidden_dim": args.hidden,
        "num_layers": args.layers,
        "dropout": 0.3,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "optimizer": "Adam",
        "epochs_ran": len(history["loss"]),
        "best_epoch_by_val_loss": best_epoch,
        "train_loss_at_best": history["loss"][best_epoch - 1],
        "val_loss_at_best": history["val_loss"][best_epoch - 1],
        "train_perplexity_at_best": history["perplexity"][best_epoch - 1],
        "val_perplexity_at_best": history["val_perplexity"][best_epoch - 1],
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "history": history,
        "weights": "weights/recipe/recipe_lstm.pt",
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("метрики:", OUT_DIR / "metrics.json")


if __name__ == "__main__":
    main()

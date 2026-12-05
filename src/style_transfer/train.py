"""Трансферное обучение классификатора архитектурного стиля.

По методичке варианта 31 базовая модель главы 2 — Xception.
Для сравнения дополнительно обучаются MobileNetV2, EfficientNetB0 и VGG16:
в задании к блокноту требуется выбрать лучшую из четырёх моделей.
Основа заморожена, обучается только новый полносвязный слой.
"""

from __future__ import annotations

import argparse
import json
import random
import zipfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
ZIP_PATH = ROOT / "datasets" / "architectural_styles.zip"
DATA_DIR = ROOT / "data" / "architectural_styles"
OUT_DIR = ROOT / "outputs" / "style"
WEIGHT_DIR = ROOT / "weights" / "style"
SEED = 123

RU_LABELS = {
    "gothic": "готика",
    "baroque": "барокко",
    "neoclassical": "классицизм",
    "art_nouveau": "модерн",
    "constructivism": "конструктивизм",
    "brutalism": "брутализм",
}

# Имена timm соответствуют моделям Keras из методического блокнота.
MODELS = {
    "xception": {"timm": "legacy_xception", "input": 299, "role": "модель варианта 31"},
    "mobilenet_v2": {"timm": "mobilenetv2_100", "input": 224, "role": "сравнение, лёгкая модель"},
    "efficientnet_b0": {"timm": "efficientnet_b0", "input": 224, "role": "сравнение, лёгкая модель"},
    "vgg16": {"timm": "vgg16", "input": 224, "role": "сравнение, базовая свёрточная сеть"},
}


@dataclass
class Sample:
    path: Path
    label: int


class ImageFolder(Dataset):
    def __init__(self, samples: list[Sample], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = Image.open(sample.path).convert("RGB")
        tensor = self.transform(image)
        return tensor, sample.label


def require_gpu() -> torch.device:
    if not torch.cuda.is_available():
        raise SystemExit("Нужна локальная CUDA GPU. Обучение на CPU и в облаке не используется.")
    name = torch.cuda.get_device_name(0)
    print(f"GPU: {name}")
    return torch.device("cuda")


def ensure_dataset() -> Path:
    marker = DATA_DIR / "gothic"
    if marker.exists() and any(marker.glob("*.jpg")):
        return DATA_DIR
    if not ZIP_PATH.exists():
        raise SystemExit(
            "Нет датасета. Сначала выполните: python -m src.style_transfer.collect_dataset"
        )
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as archive:
        archive.extractall(DATA_DIR)
    return DATA_DIR


def stratified_split(root: Path, val_part: float = 0.3) -> tuple[list[str], list[Sample], list[Sample]]:
    class_names = sorted(path.name for path in root.iterdir() if path.is_dir())
    rng = random.Random(SEED)
    train_samples: list[Sample] = []
    val_samples: list[Sample] = []
    for label, name in enumerate(class_names):
        files = sorted((root / name).glob("*.jpg"))
        order = files[:]
        rng.shuffle(order)
        val_count = max(1, int(round(len(order) * val_part)))
        val_files = order[:val_count]
        train_files = order[val_count:]
        if not train_files:
            raise SystemExit(f"В классе {name} слишком мало изображений для разбиения.")
        train_samples.extend(Sample(path, label) for path in train_files)
        val_samples.extend(Sample(path, label) for path in val_files)
    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    return class_names, train_samples, val_samples


def build_transform(model_name: str, image_size: int):
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    config = timm.data.resolve_model_data_config(model)
    config["input_size"] = (3, image_size, image_size)
    transform = timm.data.create_transform(**config, is_training=False)
    feature_dim = model.num_features
    del model
    return transform, feature_dim


def pooled_features(backbone: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """Признак ствола без исходного классификатора: карта признаков и среднее по пространству.

    У VGG вызов модели с num_classes=0 всё ещё проходит через полносвязный блок ImageNet
    на 4096 чисел. Методичка просит замороженный ствол и новую голову, поэтому этот блок
    отбрасывается у всех четырёх сетей одинаково.
    """
    features = backbone.forward_features(images)
    if features.ndim == 4:
        features = features.mean(dim=(2, 3))
    return features


@torch.no_grad()
def extract_features(backbone: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    backbone.eval()
    features: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for images, target in loader:
        images = images.to(device, non_blocking=True)
        features.append(pooled_features(backbone, images).detach().cpu())
        labels.append(target)
    return torch.cat(features), torch.cat(labels)


def train_head(
    features_train: torch.Tensor,
    labels_train: torch.Tensor,
    features_val: torch.Tensor,
    labels_val: torch.Tensor,
    device: torch.device,
    max_epochs: int,
) -> tuple[nn.Linear, dict]:
    model = nn.Linear(features_train.shape[1], int(labels_train.max()) + 1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-7)
    loss_fn = nn.CrossEntropyLoss()
    history = {"accuracy": [], "loss": [], "val_accuracy": [], "val_loss": []}
    best_state = None
    best_val = float("inf")
    rises = 0
    previous = None
    x_train = features_train.to(device)
    y_train = labels_train.to(device)
    x_val = features_val.to(device)
    y_val = labels_val.to(device)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED)
    for epoch in range(max_epochs):
        model.train()
        permutation = torch.randperm(x_train.shape[0], generator=generator)
        total_loss = 0.0
        total_correct = 0
        seen = 0
        for start in range(0, x_train.shape[0], 64):
            index = permutation[start : start + 64]
            logits = model(x_train[index])
            loss = loss_fn(logits, y_train[index])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * index.shape[0]
            total_correct += int((logits.argmax(dim=1) == y_train[index]).sum())
            seen += int(index.shape[0])
        model.eval()
        with torch.no_grad():
            val_logits = model(x_val)
            val_loss = float(loss_fn(val_logits, y_val).item())
            val_pred = val_logits.argmax(dim=1)
            val_acc = float((val_pred == y_val).float().mean())
        history["loss"].append(total_loss / seen)
        history["accuracy"].append(total_correct / seen)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if previous is not None and val_loss > previous:
            rises += 1
        else:
            rises = 0
        previous = val_loss
        print(
            f"  эпоха {epoch + 1:02d}  loss {history['loss'][-1]:.4f}  "
            f"acc {history['accuracy'][-1]:.4f}  val_loss {val_loss:.4f}  val_acc {val_acc:.4f}"
        )
        if rises >= 3 and epoch >= 4:
            print("  остановка: проверочные потери растут три эпохи подряд")
            break
    model.load_state_dict(best_state)
    return model, history


def save_curves(history: dict, path: Path, title: str) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = range(1, len(history["loss"]) + 1)
    axes[0].plot(epochs, history["accuracy"], label="На обучающей")
    axes[0].plot(epochs, history["val_accuracy"], label="На проверочной")
    axes[0].set_title("Точность")
    axes[0].set_xlabel("Эпоха")
    axes[0].legend()
    axes[1].plot(epochs, history["loss"], label="На обучающей")
    axes[1].plot(epochs, history["val_loss"], label="На проверочной")
    axes[1].set_title("Потери")
    axes[1].set_xlabel("Эпоха")
    axes[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def save_confusion(matrix: np.ndarray, labels: list[str], path: Path, title: str) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(7.2, 6))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    ax.set_title(title)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run_model(key: str, spec: dict, class_names: list[str], train_samples: list[Sample], val_samples: list[Sample], device: torch.device, max_epochs: int) -> dict:
    print(f"\n=== {key} ({spec['timm']}) ===")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    transform, _ = build_transform(spec["timm"], spec["input"])
    train_loader = DataLoader(ImageFolder(train_samples, transform), batch_size=32, shuffle=False, num_workers=0)
    val_loader = DataLoader(ImageFolder(val_samples, transform), batch_size=32, shuffle=False, num_workers=0)
    backbone = timm.create_model(spec["timm"], pretrained=True, num_classes=0).to(device)
    backbone.eval()
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    x_train, y_train = extract_features(backbone, train_loader, device)
    x_val, y_val = extract_features(backbone, val_loader, device)
    feature_dim = int(x_train.shape[1])
    print(f"  размер входа {spec['input']}, признаков {feature_dim}")
    head, history = train_head(x_train, y_train, x_val, y_val, device, max_epochs)
    head.eval()
    with torch.no_grad():
        val_pred = head(x_val.to(device)).argmax(dim=1).cpu().numpy()
    y_true = y_val.numpy()
    ru_names = [RU_LABELS.get(name, name) for name in class_names]
    report = classification_report(
        y_true,
        val_pred,
        target_names=ru_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, val_pred)
    best_epoch = int(np.argmin(history["val_loss"])) + 1
    result = {
        "key": key,
        "timm_name": spec["timm"],
        "role": spec["role"],
        "input_size": spec["input"],
        "feature_dim": feature_dim,
        "trainable_parameters": int(sum(p.numel() for p in head.parameters())),
        "frozen_backbone": True,
        "epochs_ran": len(history["loss"]),
        "best_epoch_by_val_loss": best_epoch,
        "train_accuracy_at_best": history["accuracy"][best_epoch - 1],
        "val_accuracy_at_best": history["val_accuracy"][best_epoch - 1],
        "train_loss_at_best": history["loss"][best_epoch - 1],
        "val_loss_at_best": history["val_loss"][best_epoch - 1],
        "val_accuracy_final_weights": float(accuracy_score(y_true, val_pred)),
        "val_macro_f1": float(f1_score(y_true, val_pred, average="macro")),
        "history": history,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "class_names": class_names,
        "class_names_ru": ru_names,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHT_DIR.mkdir(parents=True, exist_ok=True)
    save_curves(history, OUT_DIR / f"{key}_curves.png", key)
    save_confusion(matrix, ru_names, OUT_DIR / f"{key}_confusion.png", f"Матрица ошибок: {key}")
    weight_path = WEIGHT_DIR / f"{key}_head.pt"
    torch.save(
        {
            "state_dict": head.state_dict(),
            "class_names": class_names,
            "timm_name": spec["timm"],
            "input_size": spec["input"],
            "feature_dim": feature_dim,
        },
        weight_path,
    )
    result["weights"] = str(weight_path.relative_to(ROOT)).replace("\\", "/")
    del backbone
    torch.cuda.empty_cache()
    return result


def save_dataset_grid(class_names: list[str], train_samples: list[Sample]) -> None:
    chosen: dict[int, Sample] = {}
    for sample in train_samples:
        chosen.setdefault(sample.label, sample)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    for ax, label in zip(axes.ravel(), range(len(class_names))):
        image = Image.open(chosen[label].path)
        ax.imshow(image)
        ax.set_axis_off()
        ax.set_title(RU_LABELS[class_names[label]])
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "dataset_examples.png", dpi=140)
    plt.close(fig)


def save_examples(class_names: list[str], val_samples: list[Sample], results: list[dict]) -> None:
    """Один и тот же проверочный снимок каждого класса для всех моделей."""
    chosen: dict[int, Sample] = {}
    for sample in sorted(val_samples, key=lambda item: str(item.path)):
        chosen.setdefault(sample.label, sample)
    rows = []
    device = torch.device("cuda")
    loaded = []
    for result in results:
        checkpoint = torch.load(ROOT / result["weights"], map_location="cpu", weights_only=False)
        head = nn.Linear(checkpoint["feature_dim"], len(class_names))
        head.load_state_dict(checkpoint["state_dict"])
        head.to(device).eval()
        backbone = timm.create_model(checkpoint["timm_name"], pretrained=True, num_classes=0).to(device).eval()
        transform, _ = build_transform(checkpoint["timm_name"], checkpoint["input_size"])
        loaded.append((result["key"], backbone, head, transform))
    for label, sample in chosen.items():
        image = Image.open(sample.path).convert("RGB")
        row = {"file": str(sample.path.relative_to(DATA_DIR)).replace("\\", "/"), "true": RU_LABELS[class_names[label]]}
        for key, backbone, head, transform in loaded:
            tensor = transform(image).unsqueeze(0).to(device)
            with torch.no_grad():
                features = pooled_features(backbone, tensor)
                probs = torch.softmax(head(features), dim=1)[0]
                pred = int(probs.argmax())
            row[key] = {"pred": RU_LABELS[class_names[pred]], "prob": round(float(probs[pred]), 4)}
        rows.append(row)
    (OUT_DIR / "sample_predictions.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    best_key = max(results, key=lambda item: item["val_macro_f1"])["key"]
    for ax, row in zip(axes.ravel(), rows):
        image = Image.open(DATA_DIR / row["file"])
        ax.imshow(image)
        ax.set_axis_off()
        pred = row[best_key]
        ax.set_title(f"{row['true']} → {pred['pred']} ({pred['prob']:.2f})", fontsize=9)
    fig.suptitle(f"Проверочные снимки, модель {best_key}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "sample_predictions.png", dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучить головы четырёх предобученных CNN")
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--models", nargs="*", default=list(MODELS))
    args = parser.parse_args()
    device = require_gpu()
    root = ensure_dataset()
    class_names, train_samples, val_samples = stratified_split(root)
    print(f"классы: {class_names}")
    print(f"обучающих {len(train_samples)}, проверочных {len(val_samples)}")
    save_dataset_grid(class_names, train_samples)
    results = []
    for key in args.models:
        results.append(run_model(key, MODELS[key], class_names, train_samples, val_samples, device, args.max_epochs))
    save_examples(class_names, val_samples, results)
    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "seed": SEED,
        "val_part": 0.3,
        "batch_size": 64,
        "optimizer": "Adam",
        "learning_rate": 1e-3,
        "loss": "CrossEntropyLoss",
        "train_images": len(train_samples),
        "val_images": len(val_samples),
        "class_names": class_names,
        "models": results,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("метрики:", OUT_DIR / "metrics.json")


if __name__ == "__main__":
    main()

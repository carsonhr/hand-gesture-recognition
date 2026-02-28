#!/usr/bin/env python3
"""
Strict reproduction pipeline for the paper:
- MediaPipe 21x3 keypoints
- 3x3 standard conv
- 3 HLU blocks
  - channel compression via Fire module
  - channel shuffle
  - depthwise separable convolution
- GAP + FC + Softmax

This script trains and evaluates on:
- NUS Hand Posture dataset-II
- ASL Alphabet
"""

import json
import os
import re
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")


def seed_everything(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class DatasetConfig:
    name: str
    path: str
    epochs: int = 100
    batch_size: int = 64
    min_class_samples: int = 2
    max_images_per_class: Optional[int] = None


class HandKeypointExtractor:
    """Extract 63-D keypoints (21 landmarks * xyz) with MediaPipe Hands."""

    def __init__(self) -> None:
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=True,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def extract(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        results = self.hands.process(image_rgb)
        if not results.multi_hand_landmarks:
            return None

        keypoints: List[float] = []
        for lm in results.multi_hand_landmarks[0].landmark:
            keypoints.extend([lm.x, lm.y, lm.z])
        return np.asarray(keypoints, dtype=np.float32)

    def close(self) -> None:
        self.hands.close()


def discover_classes_and_images(root_dir: Path) -> Tuple[List[str], Dict[str, List[Path]]]:
    """Support both folder-based and filename-based class layouts."""

    items = list(root_dir.iterdir())
    has_subdirs = any(p.is_dir() for p in items)

    if has_subdirs:
        classes = sorted([p.name for p in items if p.is_dir()])
        image_map: Dict[str, List[Path]] = {}
        for cls in classes:
            cls_dir = root_dir / cls
            files = sorted(
                [
                    p
                    for p in cls_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                ]
            )
            image_map[cls] = files
        return classes, image_map

    pattern = re.compile(r"^([a-zA-Z])\s*(?:\(\d+\))?\.", re.IGNORECASE)
    classes = sorted(
        {
            m.group(1)
            for p in items
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            for m in [pattern.match(p.name)]
            if m
        }
    )

    image_map = {}
    for cls in classes:
        cls_pattern = re.compile(rf"^{re.escape(cls)}\s*(?:\(\d+\))?\.", re.IGNORECASE)
        image_map[cls] = sorted(
            [
                p
                for p in items
                if p.is_file()
                and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                and cls_pattern.match(p.name)
            ]
        )
    return classes, image_map


def extract_dataset_features(
    cfg: DatasetConfig,
    extractor: HandKeypointExtractor,
    cache_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[str, int], int]:
    """Extract keypoints and cache them for deterministic reruns."""

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{cfg.name.replace(' ', '_')}_mediapipe_cache.npz"

    if cache_file.exists():
        npz = np.load(cache_file, allow_pickle=True)
        X = npz["X"].astype(np.float32)
        y = npz["y"].astype(np.int64)
        classes = npz["classes"].tolist()
        class_counts = json.loads(str(npz["class_counts"][0]))
        skipped = int(npz["skipped"][0])
        return X, y, classes, class_counts, skipped

    root = Path(cfg.path)
    if not root.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {root}")

    classes, image_map = discover_classes_and_images(root)

    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    class_counts: Dict[str, int] = {c: 0 for c in classes}
    skipped = 0

    print(f"Detected {len(classes)} raw classes for {cfg.name}")

    t0 = time.time()

    for class_idx, class_name in enumerate(classes):
        images = image_map[class_name]
        if cfg.max_images_per_class is not None:
            images = images[: cfg.max_images_per_class]

        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img = cv2.resize(img, (224, 224))
            kp = extractor.extract(img)
            if kp is None:
                skipped += 1
                continue

            X_list.append(kp)
            y_list.append(class_idx)
            class_counts[class_name] += 1

        elapsed = time.time() - t0
        print(
            f"  [{cfg.name}] class {class_idx + 1}/{len(classes)}: {class_name}, "
            f"valid={class_counts[class_name]}, elapsed={elapsed:.1f}s"
        )

    kept_classes = [c for c in classes if class_counts[c] >= cfg.min_class_samples]
    dropped_classes = [c for c in classes if class_counts[c] < cfg.min_class_samples]

    if dropped_classes:
        print(f"  [{cfg.name}] drop classes (<{cfg.min_class_samples} valid samples): {dropped_classes}")

    old_to_new = {classes.index(c): i for i, c in enumerate(kept_classes)}

    X_filtered: List[np.ndarray] = []
    y_filtered: List[int] = []

    for kp, old_y in zip(X_list, y_list):
        if old_y in old_to_new:
            X_filtered.append(kp)
            y_filtered.append(old_to_new[old_y])

    if not X_filtered:
        raise RuntimeError(f"No valid samples extracted for {cfg.name}")

    X = np.asarray(X_filtered, dtype=np.float32)
    y = np.asarray(y_filtered, dtype=np.int64)

    kept_counts = {c: class_counts[c] for c in kept_classes}

    np.savez_compressed(
        cache_file,
        X=X,
        y=y,
        classes=np.asarray(kept_classes, dtype=object),
        class_counts=np.asarray([json.dumps(kept_counts)]),
        skipped=np.asarray([skipped]),
    )

    return X, y, kept_classes, kept_counts, skipped


def channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    if groups <= 1:
        return x
    b, c, h, w = x.size()
    if c % groups != 0:
        return x
    x = x.view(b, groups, c // groups, h, w)
    x = x.transpose(1, 2).contiguous()
    return x.view(b, c, h, w)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


class FireModule(nn.Module):
    """Squeeze-Expand channel compression module."""

    def __init__(self, in_channels: int, out_channels: int, squeeze_ratio: float = 0.5) -> None:
        super().__init__()
        squeeze_channels = max(8, int(in_channels * squeeze_ratio))
        e1 = out_channels // 2
        e3 = out_channels - e1

        self.squeeze = nn.Sequential(
            nn.Conv2d(in_channels, squeeze_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(squeeze_channels),
            nn.ReLU(inplace=True),
        )
        self.expand1 = nn.Conv2d(squeeze_channels, e1, kernel_size=1, bias=False)
        self.expand3 = nn.Conv2d(squeeze_channels, e3, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.squeeze(x)
        x1 = self.expand1(x)
        x3 = self.expand3(x)
        out = torch.cat([x1, x3], dim=1)
        out = self.bn(out)
        return self.act(out)


class HybridLightweightUnit(nn.Module):
    """HLU: linear branch + fire/depthwise branch + shuffle fusion."""

    def __init__(self, in_channels: int, out_channels: int, squeeze_ratio: float = 0.5) -> None:
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        self.branch2_fire = FireModule(in_channels, out_channels, squeeze_ratio=squeeze_ratio)
        self.branch2_ds = DepthwiseSeparableConv(out_channels, out_channels)

        self.out_bn = nn.BatchNorm2d(out_channels * 2)
        self.out_act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b1 = self.branch1(x)
        b2 = self.branch2_fire(x)
        b2 = channel_shuffle(b2, groups=2)
        b2 = self.branch2_ds(b2)

        out = torch.cat([b1, b2], dim=1)
        out = channel_shuffle(out, groups=2)
        out = self.out_bn(out)
        return self.out_act(out)


class LightweightGestureNetwork(nn.Module):
    """Paper architecture: 3x3 conv + 3x HLU + GAP + FC."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.initial_conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.hlu1 = HybridLightweightUnit(32, 32, squeeze_ratio=0.5)
        self.hlu2 = HybridLightweightUnit(64, 32, squeeze_ratio=0.5)
        self.hlu3 = HybridLightweightUnit(64, 32, squeeze_ratio=0.5)

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        x = x.view(b, 1, 7, 9)
        x = self.initial_conv(x)
        x = self.hlu1(x)
        x = self.hlu2(x)
        x = self.hlu3(x)
        x = self.gap(x).view(b, -1)
        return self.classifier(x)


class GestureDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_kb(model: nn.Module) -> float:
    p = sum(t.numel() * t.element_size() for t in model.parameters())
    b = sum(t.numel() * t.element_size() for t in model.buffers())
    return (p + b) / 1024.0


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    epochs: int,
    device: torch.device,
) -> None:
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pred = logits.argmax(dim=1)
            total += by.size(0)
            correct += (pred == by).sum().item()

        scheduler.step()

        if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"    Epoch {epoch:3d}/{epochs} | loss={total_loss / max(1, len(train_loader)):.4f} "
                f"| train_acc={100.0 * correct / max(1, total):.2f}%"
            )


def evaluate_model(model: nn.Module, test_loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    preds: List[int] = []
    labels: List[int] = []

    with torch.no_grad():
        for bx, by in test_loader:
            bx = bx.to(device)
            logits = model(bx)
            pred = logits.argmax(dim=1).cpu().numpy().tolist()
            preds.extend(pred)
            labels.extend(by.numpy().tolist())

    acc = accuracy_score(labels, preds) * 100.0
    f1 = f1_score(labels, preds, average="weighted") * 100.0
    kappa = cohen_kappa_score(labels, preds)
    return {"accuracy": acc, "f1": f1, "kappa": float(kappa)}


def run_dataset(
    cfg: DatasetConfig,
    extractor: HandKeypointExtractor,
    cache_dir: Path,
    output_dir: Path,
    device: torch.device,
) -> Dict[str, object]:
    print("\n" + "=" * 72)
    print(f"Dataset: {cfg.name}")
    print(f"Path: {cfg.path}")
    print("=" * 72)

    X, y, classes, class_counts, skipped = extract_dataset_features(cfg, extractor, cache_dir)

    print(f"  classes_kept={len(classes)}")
    print(f"  total_valid={len(X)}, skipped={skipped}")
    print(f"  class_counts={class_counts}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print(f"  split train={len(X_train)} test={len(X_test)}")

    train_loader = DataLoader(GestureDataset(X_train, y_train), batch_size=cfg.batch_size, shuffle=True)
    test_loader = DataLoader(GestureDataset(X_test, y_test), batch_size=cfg.batch_size, shuffle=False)

    model = LightweightGestureNetwork(num_classes=len(classes)).to(device)

    params = count_params(model)
    size_kb = model_size_kb(model)
    print(f"  model params={params:,} ({params / 1024.0:.2f} KB), size={size_kb:.2f} KB")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

    t0 = time.time()
    train_model(model, train_loader, criterion, optimizer, scheduler, cfg.epochs, device)
    train_seconds = time.time() - t0

    metrics = evaluate_model(model, test_loader, device)
    print(
        f"  result acc={metrics['accuracy']:.4f}% f1={metrics['f1']:.4f}% "
        f"kappa={metrics['kappa']:.6f}"
    )

    ckpt_path = output_dir / f"{cfg.name.replace(' ', '_')}_paper_strict_model.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": classes,
            "num_classes": len(classes),
            "metrics": metrics,
            "train_seconds": train_seconds,
            "params": params,
            "model_size_kb": size_kb,
            "config": {
                "dataset": cfg.name,
                "epochs": cfg.epochs,
                "batch_size": cfg.batch_size,
                "min_class_samples": cfg.min_class_samples,
                "max_images_per_class": cfg.max_images_per_class,
            },
        },
        ckpt_path,
    )
    print(f"  checkpoint: {ckpt_path}")

    return {
        "dataset": cfg.name,
        "classes": len(classes),
        "samples": int(len(X)),
        "skipped": int(skipped),
        "params": int(params),
        "model_size_kb": float(size_kb),
        "train_seconds": float(train_seconds),
        **metrics,
        "checkpoint": str(ckpt_path),
    }


def main() -> None:
    seed_everything(42)

    print("=" * 72)
    print("Paper Strict Reproduction: MediaPipe + 3xHLU (Fire+Shuffle+DWConv)")
    print("=" * 72)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    print(f"mediapipe={mp.__version__}")

    base_dir = Path(__file__).resolve().parent
    output_dir = base_dir / "models"
    cache_dir = base_dir / "cache"
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets = [
        DatasetConfig(
            name="NUS-II",
            path=str(base_dir / "datasets/NUS Hand Posture dataset-II/Hand Postures"),
            epochs=100,
            batch_size=64,
            min_class_samples=2,
            max_images_per_class=None,
        ),
        DatasetConfig(
            name="ASL_Alphabet",
            path=str(base_dir / "datasets/asl_alphabet_train/asl_alphabet_train"),
            epochs=100,
            batch_size=128,
            min_class_samples=2,
            max_images_per_class=None,
        ),
    ]

    extractor = HandKeypointExtractor()

    all_results: List[Dict[str, object]] = []
    try:
        for cfg in datasets:
            if not Path(cfg.path).exists():
                print(f"skip {cfg.name}: path not found")
                continue
            result = run_dataset(cfg, extractor, cache_dir, output_dir, device)
            all_results.append(result)
    finally:
        extractor.close()

    print("\n" + "=" * 72)
    print("Summary")
    print("=" * 72)
    for r in all_results:
        print(
            f"{r['dataset']:<14} classes={r['classes']:>2} samples={r['samples']:>6} "
            f"acc={r['accuracy']:>8.4f}% f1={r['f1']:>8.4f}% "
            f"kappa={r['kappa']:.6f} size={r['model_size_kb']:.2f}KB"
        )

    summary_path = output_dir / "paper_strict_results.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"summary json: {summary_path}")


if __name__ == "__main__":
    main()

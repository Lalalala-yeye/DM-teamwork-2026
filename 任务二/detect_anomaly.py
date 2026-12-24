"""任务二：图像异常检测。

对 hazelnut 和 zipper 分别建模。主方法只用训练集中的正常样本
（train/good）学习正常外观，再给测试图打异常分数。
train/bad 只用于挑选判定阈值；image_anomaly_labels.json 只在最后评估时使用。

运行（在「任务二」目录下）：

    pip install -r requirements.txt
    python detect_anomaly.py

结果写到 outputs/。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Image_Anomaly_Detection"
LABEL_PATH = DATA_DIR / "image_anomaly_labels.json"
OUTPUT_DIR = ROOT / "outputs"
CATEGORIES = ("hazelnut", "zipper")
RANDOM_STATE = 0
PATCH_GRID = 14
CORESET_RATIO = 0.1
KNN_K = 5


def list_pngs(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*.png") if p.is_file())


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


class FeatureExtractor:
    """冻结的 ResNet18：同时给出全局向量和中层 patch 特征。"""

    def __init__(self) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        backbone = models.resnet18(weights=weights)
        backbone.fc = torch.nn.Identity()
        self.backbone = backbone.to(self.device).eval()
        self.maps: dict[str, torch.Tensor] = {}
        self.backbone.layer2.register_forward_hook(self._hook("layer2"))
        self.backbone.layer3.register_forward_hook(self._hook("layer3"))
        self.preprocess = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def _hook(self, name: str):
        def _store(_module, _inputs, output):
            self.maps[name] = output

        return _store

    @torch.no_grad()
    def extract(self, paths: list[Path], batch_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
        global_feats = []
        patch_feats = []
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            tensors = [self.preprocess(load_rgb(path)) for path in batch_paths]
            batch = torch.stack(tensors).to(self.device)
            pooled = self.backbone(batch)
            layer2 = self.maps["layer2"]
            layer3 = F.interpolate(self.maps["layer3"], size=layer2.shape[-2:], mode="bilinear", align_corners=False)
            merged = torch.cat([layer2, layer3], dim=1)
            merged = F.avg_pool2d(merged, kernel_size=3, stride=1, padding=1)
            merged = F.adaptive_avg_pool2d(merged, PATCH_GRID)
            merged = F.normalize(merged, dim=1)
            patches = merged.permute(0, 2, 3, 1).reshape(merged.size(0), PATCH_GRID * PATCH_GRID, merged.size(1))
            global_feats.append(pooled.cpu().numpy())
            patch_feats.append(patches.cpu().numpy())
            done = min(start + batch_size, len(paths))
            print(f"  特征 {done}/{len(paths)}")
        return np.vstack(global_feats).astype(np.float32), np.vstack(patch_feats).astype(np.float32)


def cache_features(
    extractor: FeatureExtractor,
    paths: list[Path],
    cache_path: Path,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    names = [str(path.relative_to(DATA_DIR)).replace("\\", "/") for path in paths]
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        if cached["names"].tolist() == names:
            print(f"使用已保存特征：{cache_path.name}")
            return cached["global_feats"], cached["patch_feats"], names
    print(f"提取特征：{cache_path.name}，设备 {extractor.device}")
    global_feats, patch_feats = extractor.extract(paths)
    np.savez(cache_path, global_feats=global_feats, patch_feats=patch_feats, names=np.array(names))
    return global_feats, patch_feats, names


def coreset_indices(features: np.ndarray, ratio: float, rng: np.random.Generator) -> np.ndarray:
    n_keep = max(1, int(round(len(features) * ratio)))
    if n_keep >= len(features):
        return np.arange(len(features))
    return np.sort(rng.choice(len(features), size=n_keep, replace=False))


def patchcore_scores(bank: np.ndarray, patches: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每张图的异常分数取 patch 到正常记忆库的最近邻距离最大值。"""
    nn = NearestNeighbors(n_neighbors=1, algorithm="brute", metric="euclidean")
    nn.fit(bank)
    n_images, n_patches, dim = patches.shape
    flat = patches.reshape(n_images * n_patches, dim)
    distances, _ = nn.kneighbors(flat, return_distance=True)
    maps = distances.reshape(n_images, PATCH_GRID, PATCH_GRID)
    scores = maps.reshape(n_images, -1).max(axis=1)
    return scores.astype(np.float64), maps.astype(np.float64)


def knn_scores(train_good: np.ndarray, query: np.ndarray, k: int = KNN_K) -> np.ndarray:
    k = min(k, len(train_good))
    nn = NearestNeighbors(n_neighbors=k, algorithm="brute", metric="euclidean")
    nn.fit(train_good)
    distances, _ = nn.kneighbors(query, return_distance=True)
    return distances.mean(axis=1)


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return float(np.median(scores))
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.nanargmax(f1))])


def evaluate_binary(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "auroc": float(roc_auc_score(y_true, scores)),
        "auprc": float(average_precision_score(y_true, scores)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "y_pred": y_pred,
    }


def save_roc(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path, title: str) -> None:
    plt.figure(figsize=(5.2, 4.2))
    for name, (y_true, scores) in curves.items():
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc = roc_auc_score(y_true, scores)
        plt.plot(fpr, tpr, label=f"{name} (AUROC={auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_score_hist(y_true: np.ndarray, scores: np.ndarray, threshold: float, path: Path, title: str) -> None:
    plt.figure(figsize=(5.2, 4.2))
    plt.hist(scores[y_true == 0], bins=15, alpha=0.7, label="good")
    plt.hist(scores[y_true == 1], bins=15, alpha=0.7, label="bad")
    plt.axvline(threshold, color="black", linestyle="--", label=f"threshold={threshold:.3f}")
    plt.xlabel("Anomaly score")
    plt.ylabel("Count")
    plt.title(title)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_examples(
    paths: list[Path],
    y_true: np.ndarray,
    scores: np.ndarray,
    y_pred: np.ndarray,
    maps: np.ndarray,
    path: Path,
    title: str,
) -> None:
    groups = [
        ("TN", np.where((y_true == 0) & (y_pred == 0))[0]),
        ("FP", np.where((y_true == 0) & (y_pred == 1))[0]),
        ("FN", np.where((y_true == 1) & (y_pred == 0))[0]),
        ("TP", np.where((y_true == 1) & (y_pred == 1))[0]),
    ]
    chosen: list[tuple[str, int]] = []
    for tag, indices in groups:
        if len(indices) == 0:
            continue
        order = indices[np.argsort(-scores[indices] if tag in {"FP", "TP"} else scores[indices])]
        for index in order[:2]:
            chosen.append((tag, int(index)))
    if not chosen:
        return

    columns = min(4, len(chosen))
    rows = int(np.ceil(len(chosen) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.6, rows * 2.8))
    axes = np.atleast_1d(axes).ravel()
    for axis in axes:
        axis.axis("off")
    for axis, (tag, index) in zip(axes, chosen):
        image = load_rgb(paths[index]).resize((160, 160))
        heat = maps[index]
        heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-12)
        heat_img = Image.fromarray(np.uint8(plt.cm.jet(heat)[..., :3] * 255)).resize((160, 160))
        overlay = Image.blend(image, heat_img, 0.45)
        axis.imshow(overlay)
        axis.set_title(f"{tag} score={scores[index]:.3f}", fontsize=8)
        axis.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_predictions(path: Path, names: list[str], y_true: np.ndarray, scores: np.ndarray, y_pred: np.ndarray) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["path", "true_label", "score", "pred_label"])
        for name, label, score, pred in zip(names, y_true, scores, y_pred):
            writer.writerow([name, "bad" if label == 1 else "good", f"{score:.6f}", "bad" if pred == 1 else "good"])


def run_category(category: str, extractor: FeatureExtractor, labels: dict) -> dict:
    print(f"==== {category} ====")
    train_good = list_pngs(DATA_DIR / category / "train" / "good")
    train_bad = list_pngs(DATA_DIR / category / "train" / "bad")
    test_paths = list_pngs(DATA_DIR / category / "test")
    if not train_good or not test_paths:
        raise FileNotFoundError(f"{category} 缺少训练或测试图片")

    good_global, good_patch, _ = cache_features(
        extractor, train_good, OUTPUT_DIR / f"{category}_train_good.npz"
    )
    bad_global, bad_patch, _ = cache_features(
        extractor, train_bad, OUTPUT_DIR / f"{category}_train_bad.npz"
    )
    test_global, test_patch, test_names = cache_features(
        extractor, test_paths, OUTPUT_DIR / f"{category}_test.npz"
    )

    y_train = np.array([0] * len(train_good) + [1] * len(train_bad))
    y_test = np.array([1 if labels[name]["label"] == "bad" else 0 for name in test_names])

    scaler = StandardScaler()
    good_scaled = scaler.fit_transform(good_global)
    bad_scaled = scaler.transform(bad_global)
    test_scaled = scaler.transform(test_global)

    rng = np.random.default_rng(RANDOM_STATE)
    bank_source = good_patch.reshape(-1, good_patch.shape[-1])
    bank = bank_source[coreset_indices(bank_source, CORESET_RATIO, rng)]

    train_patch = np.concatenate([good_patch, bad_patch], axis=0)
    train_global = np.concatenate([good_scaled, bad_scaled], axis=0)

    patch_train_scores, _ = patchcore_scores(bank, train_patch)
    patch_test_scores, patch_maps = patchcore_scores(bank, test_patch)
    knn_train_scores = knn_scores(good_scaled, train_global)
    knn_test_scores = knn_scores(good_scaled, test_scaled)

    iso = IsolationForest(n_estimators=200, random_state=RANDOM_STATE)
    iso.fit(good_scaled)
    iso_train_scores = -iso.score_samples(train_global)
    iso_test_scores = -iso.score_samples(test_scaled)

    methods = {
        "patchcore": (patch_train_scores, patch_test_scores),
        "global_knn": (knn_train_scores, knn_test_scores),
        "isolation_forest": (iso_train_scores, iso_test_scores),
    }

    results = []
    roc_curves = {}
    main_eval = None
    for method, (train_scores, test_scores) in methods.items():
        threshold = best_f1_threshold(y_train, train_scores)
        metrics = evaluate_binary(y_test, test_scores, threshold)
        y_pred = metrics.pop("y_pred")
        record = {"category": category, "method": method, **metrics}
        results.append(record)
        roc_curves[method] = (y_test, test_scores)
        print(
            f"{category} {method}: AUROC={metrics['auroc']:.4f} "
            f"F1={metrics['f1']:.4f} ACC={metrics['accuracy']:.4f}"
        )
        if method == "patchcore":
            main_eval = (test_scores, y_pred, threshold)
            save_score_hist(
                y_test,
                test_scores,
                threshold,
                OUTPUT_DIR / f"score_hist_{category}.png",
                f"{category} PatchCore scores",
            )
            save_examples(
                test_paths,
                y_test,
                test_scores,
                y_pred,
                patch_maps,
                OUTPUT_DIR / f"examples_{category}.png",
                f"{category} PatchCore examples",
            )
            save_predictions(
                OUTPUT_DIR / f"predictions_{category}.csv",
                test_names,
                y_test,
                test_scores,
                y_pred,
            )

    save_roc(roc_curves, OUTPUT_DIR / f"roc_{category}.png", f"{category} ROC")
    return {
        "category": category,
        "n_train_good": len(train_good),
        "n_train_bad": len(train_bad),
        "n_test": len(test_paths),
        "n_test_bad": int(y_test.sum()),
        "memory_bank": int(len(bank)),
        "results": results,
        "main_threshold": None if main_eval is None else float(main_eval[2]),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels = json.loads(LABEL_PATH.read_text(encoding="utf-8"))
    extractor = FeatureExtractor()
    payload = {
        "protocol": "one-class: fit on train/good; threshold from train good+bad; test labels only for evaluation",
        "categories": [],
    }
    for category in CATEGORIES:
        payload["categories"].append(run_category(category, extractor, labels))
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"结果已写入 {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

"""任务二：图像异常检测。

对 hazelnut 和 zipper 分别建模。主方法只用训练集中的正常样本
（train/good）学习正常外观，再给测试图打异常分数。
train/bad 只用于挑选判定阈值；image_anomaly_labels.json 只在最后评估时使用。

阈值用 5 折交叉拟合得到：每张 train/good 的分数都来自没有见过它的模型。
如果直接给已经进入记忆库的图打分，它会匹配到自己，距离偏小，阈值随之偏低。
整个流程用 5 个随机种子重复，报告均值和标准差。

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
from sklearn.model_selection import KFold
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
N_FOLDS = 5
SEEDS = (0, 1, 2, 3, 4)
METHODS = ("patchcore", "global_knn", "isolation_forest")
# 写进缓存，预处理改变后旧缓存会自动失效。
PREPROCESS_TAG = "resize224-nocrop"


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
                # 不做中心裁剪：zipper 的缺陷常在布带边缘，裁剪会把它切掉。
                transforms.Resize((224, 224)),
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
        tag = str(cached["preprocess"]) if "preprocess" in cached.files else ""
        if tag == PREPROCESS_TAG and cached["names"].tolist() == names:
            print(f"使用已保存特征：{cache_path.name}")
            return cached["global_feats"], cached["patch_feats"], names
    print(f"提取特征：{cache_path.name}，设备 {extractor.device}")
    global_feats, patch_feats = extractor.extract(paths)
    np.savez(
        cache_path,
        global_feats=global_feats,
        patch_feats=patch_feats,
        names=np.array(names),
        preprocess=np.array(PREPROCESS_TAG),
    )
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


class NormalModel:
    """只用给定的正常样本拟合三种打分方法，分数越大越异常。"""

    def __init__(self, good_global: np.ndarray, good_patch: np.ndarray, seed: int) -> None:
        self.scaler = StandardScaler().fit(good_global)
        self.good_scaled = self.scaler.transform(good_global)
        rng = np.random.default_rng(seed)
        source = good_patch.reshape(-1, good_patch.shape[-1])
        self.bank = source[coreset_indices(source, CORESET_RATIO, rng)]
        self.forest = IsolationForest(n_estimators=200, random_state=seed).fit(self.good_scaled)

    def score(self, global_feats: np.ndarray, patch_feats: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        scaled = self.scaler.transform(global_feats)
        patch, maps = patchcore_scores(self.bank, patch_feats)
        scores = {
            "patchcore": patch,
            "global_knn": knn_scores(self.good_scaled, scaled),
            "isolation_forest": -self.forest.score_samples(scaled),
        }
        return scores, maps


def cross_fitted_scores(
    good: tuple[np.ndarray, np.ndarray],
    bad: tuple[np.ndarray, np.ndarray],
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """正常图的分数来自未见过它的那一折模型；异常图从不参与拟合，取各折平均。"""
    good_scores = {method: np.zeros(len(good[0])) for method in METHODS}
    bad_scores = {method: np.zeros(len(bad[0])) for method in METHODS}
    folds = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for fit, held in folds.split(good[0]):
        model = NormalModel(good[0][fit], good[1][fit], seed)
        held_scores, _ = model.score(good[0][held], good[1][held])
        fold_bad, _ = model.score(*bad)
        for method in METHODS:
            good_scores[method][held] = held_scores[method]
            bad_scores[method] += fold_bad[method] / N_FOLDS
    return good_scores, bad_scores


def summarize_runs(runs: list[dict]) -> dict:
    keys = ("auroc", "auprc", "threshold", "accuracy", "precision", "recall", "f1", "tn", "fp", "fn", "tp")
    return {
        key: {
            "mean": float(np.mean([run[key] for run in runs])),
            "std": float(np.std([run[key] for run in runs])),
        }
        for key in keys
    }


def run_category(category: str, extractor: FeatureExtractor, labels: dict) -> dict:
    print(f"==== {category} ====")
    train_good = list_pngs(DATA_DIR / category / "train" / "good")
    train_bad = list_pngs(DATA_DIR / category / "train" / "bad")
    test_paths = list_pngs(DATA_DIR / category / "test")
    if not train_good or not train_bad or not test_paths:
        raise FileNotFoundError(f"{category} 缺少训练或测试图片")

    good = cache_features(extractor, train_good, OUTPUT_DIR / f"{category}_train_good.npz")[:2]
    bad = cache_features(extractor, train_bad, OUTPUT_DIR / f"{category}_train_bad.npz")[:2]
    test_global, test_patch, test_names = cache_features(
        extractor, test_paths, OUTPUT_DIR / f"{category}_test.npz"
    )
    y_train = np.array([0] * len(train_good) + [1] * len(train_bad))

    # 先在训练数据上定好所有模型和阈值，再读取测试标签。
    fitted = []
    for seed in SEEDS:
        good_scores, bad_scores = cross_fitted_scores(good, bad, seed)
        model = NormalModel(good[0], good[1], seed)
        seen_good, _ = model.score(*good)
        seen_bad, _ = model.score(*bad)
        test_scores, maps = model.score(test_global, test_patch)
        thresholds = {
            method: best_f1_threshold(y_train, np.concatenate([good_scores[method], bad_scores[method]]))
            for method in METHODS
        }
        # 旧做法，只作对照：用已参与拟合的正常图选阈值。
        naive_thresholds = {
            method: best_f1_threshold(y_train, np.concatenate([seen_good[method], seen_bad[method]]))
            for method in METHODS
        }
        train_good_mean = {
            method: {"seen": float(seen_good[method].mean()), "held_out": float(good_scores[method].mean())}
            for method in METHODS
        }
        fitted.append((seed, test_scores, maps, thresholds, naive_thresholds, train_good_mean))
        print(f"  种子 {seed} 完成")

    y_test = np.array([1 if labels[name]["label"] == "bad" else 0 for name in test_names])
    runs = {method: [] for method in METHODS}
    naive_runs = {method: [] for method in METHODS}
    for seed, test_scores, _, thresholds, naive_thresholds, train_good_mean in fitted:
        for method in METHODS:
            metrics = evaluate_binary(y_test, test_scores[method], thresholds[method])
            metrics.pop("y_pred")
            means = {**train_good_mean[method], "test_good": float(test_scores[method][y_test == 0].mean())}
            runs[method].append({"seed": seed, **metrics, "mean_normal_score": means})
            naive = evaluate_binary(y_test, test_scores[method], naive_thresholds[method])
            naive.pop("y_pred")
            naive_runs[method].append({"seed": seed, **naive})

    results = []
    for method in METHODS:
        summary = summarize_runs(runs[method])
        naive_summary = summarize_runs(naive_runs[method])
        results.append(
            {
                "category": category,
                "method": method,
                "summary": summary,
                "naive_threshold_summary": naive_summary,
                "runs": runs[method],
            }
        )
        print(
            f"{category} {method}: AUROC={summary['auroc']['mean']:.3f}±{summary['auroc']['std']:.3f} "
            f"P={summary['precision']['mean']:.3f} R={summary['recall']['mean']:.3f} "
            f"F1={summary['f1']['mean']:.3f}±{summary['f1']['std']:.3f} FP={summary['fp']['mean']:.1f} "
            f"| 旧阈值 F1={naive_summary['f1']['mean']:.3f} FP={naive_summary['fp']['mean']:.1f}"
        )

    # 图和逐图预测使用第一个种子。
    _, test_scores, maps, thresholds, _, _ = fitted[0]
    scores, threshold = test_scores["patchcore"], thresholds["patchcore"]
    y_pred = (scores >= threshold).astype(int)
    save_score_hist(
        y_test, scores, threshold, OUTPUT_DIR / f"score_hist_{category}.png", f"{category} PatchCore scores"
    )
    save_examples(
        test_paths, y_test, scores, y_pred, maps,
        OUTPUT_DIR / f"examples_{category}.png", f"{category} PatchCore examples",
    )
    save_predictions(OUTPUT_DIR / f"predictions_{category}.csv", test_names, y_test, scores, y_pred)
    save_roc(
        {method: (y_test, test_scores[method]) for method in METHODS},
        OUTPUT_DIR / f"roc_{category}.png",
        f"{category} ROC",
    )
    return {
        "category": category,
        "n_train_good": len(train_good),
        "n_train_bad": len(train_bad),
        "n_test": len(test_paths),
        "n_test_bad": int(y_test.sum()),
        "memory_bank": int(round(len(train_good) * PATCH_GRID**2 * CORESET_RATIO)),
        "results": results,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels = json.loads(LABEL_PATH.read_text(encoding="utf-8"))
    extractor = FeatureExtractor()
    payload = {
        "protocol": (
            "one-class: fit on train/good; threshold maximizes F1 on 5-fold cross-fitted train/good scores "
            "and train/bad scores; test labels only for evaluation"
        ),
        "preprocess": PREPROCESS_TAG,
        "seeds": list(SEEDS),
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

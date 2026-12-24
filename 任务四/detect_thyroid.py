"""任务四：无监督甲状腺疾病判断。

训练集全部为正常样本。模型只学习正常分布，测试时把偏离正常规律的点判为患病。
测试集标签只在最后评估时使用。

运行（在「任务四」目录下）：

    pip install -r requirements.txt
    python detect_thyroid.py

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
from sklearn.covariance import EmpiricalCovariance
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "thyroid" / "train-set.csv"
TEST_PATH = ROOT / "thyroid" / "test-set.csv"
OUTPUT_DIR = ROOT / "outputs"
RANDOM_STATE = 0
TRAIN_QUANTILE = 0.95  # 训练集全是正常样本，用 95% 分位数做阈值


def load_csv(path: Path, has_label: bool) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        header = next(reader)
        rows = list(reader)
    if has_label:
        features = np.array([[float(x) for x in row[:-1]] for row in rows], dtype=np.float64)
        labels = np.array([int(float(row[-1])) for row in rows], dtype=int)
        return features, labels, header[:-1]
    features = np.array([[float(x) for x in row] for row in rows], dtype=np.float64)
    return features, None, header


def mahalanobis_scores(train: np.ndarray, query: np.ndarray) -> np.ndarray:
    cov = EmpiricalCovariance().fit(train)
    return cov.mahalanobis(query)


def evaluate(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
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


def save_feature_box(train: np.ndarray, test: np.ndarray, y_test: np.ndarray, names: list[str], path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.6))
    groups = [
        ("train normal", train),
        ("test normal", test[y_test == 0]),
        ("test disease", test[y_test == 1]),
    ]
    for idx, axis in enumerate(axes.ravel()):
        axis.boxplot([group[:, idx] for _, group in groups], tick_labels=[name for name, _ in groups])
        axis.set_title(names[idx])
        axis.tick_params(axis="x", labelrotation=20, labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_pca(train: np.ndarray, test: np.ndarray, y_test: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca.fit(train)
    train_2d = pca.transform(train)
    test_2d = pca.transform(test)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    axes[0].scatter(train_2d[:, 0], train_2d[:, 1], s=8, alpha=0.35, label="train normal")
    axes[0].scatter(test_2d[y_test == 0, 0], test_2d[y_test == 0, 1], s=10, alpha=0.45, label="test normal")
    axes[0].scatter(test_2d[y_test == 1, 0], test_2d[y_test == 1, 1], s=16, alpha=0.8, label="test disease")
    axes[0].set_title("PCA colored by true label")
    axes[0].legend(fontsize=8)
    axes[1].scatter(test_2d[y_pred == 0, 0], test_2d[y_pred == 0, 1], s=10, alpha=0.45, label="pred normal")
    axes[1].scatter(test_2d[y_pred == 1, 0], test_2d[y_pred == 1, 1], s=16, alpha=0.8, label="pred disease")
    axes[1].set_title("PCA colored by prediction")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_roc(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    plt.figure(figsize=(5.2, 4.2))
    for name, (y_true, scores) in curves.items():
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc = roc_auc_score(y_true, scores)
        plt.plot(fpr, tpr, label=f"{name} (AUROC={auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Thyroid ROC")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_score_hist(y_true: np.ndarray, scores: np.ndarray, threshold: float, path: Path, title: str) -> None:
    plt.figure(figsize=(5.2, 4.2))
    plt.hist(scores[y_true == 0], bins=30, alpha=0.7, label="normal")
    plt.hist(scores[y_true == 1], bins=30, alpha=0.7, label="disease")
    plt.axvline(threshold, color="black", linestyle="--", label=f"threshold={threshold:.3f}")
    plt.xlabel("Anomaly score")
    plt.ylabel("Count")
    plt.title(title)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_confusion(y_true: np.ndarray, y_pred: np.ndarray, path: Path, title: str) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure(figsize=(4.4, 3.8))
    plt.imshow(matrix, cmap="Blues")
    plt.xticks([0, 1], ["normal", "disease"])
    plt.yticks([0, 1], ["normal", "disease"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(matrix[i, j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    x_train, _, feature_names = load_csv(TRAIN_PATH, has_label=False)
    x_test, y_test, _ = load_csv(TEST_PATH, has_label=True)
    assert y_test is not None

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(x_train)
    test_scaled = scaler.transform(x_test)

    models = {
        "isolation_forest": IsolationForest(n_estimators=300, random_state=RANDOM_STATE),
        "one_class_svm": OneClassSVM(kernel="rbf", gamma="scale", nu=0.05),
        "lof": LocalOutlierFactor(n_neighbors=35, novelty=True),
    }

    results = []
    curves = {}
    score_bank = {}
    for name, model in models.items():
        model.fit(train_scaled)
        train_scores = -model.score_samples(train_scaled)
        test_scores = -model.score_samples(test_scaled)
        threshold = float(np.quantile(train_scores, TRAIN_QUANTILE))
        metrics = evaluate(y_test, test_scores, threshold)
        y_pred = metrics.pop("y_pred")
        record = {"method": name, **metrics}
        results.append(record)
        curves[name] = (y_test, test_scores)
        score_bank[name] = (test_scores, y_pred, threshold)
        print(
            f"{name}: AUROC={metrics['auroc']:.4f} F1={metrics['f1']:.4f} "
            f"P={metrics['precision']:.4f} R={metrics['recall']:.4f}"
        )

    train_maha = mahalanobis_scores(train_scaled, train_scaled)
    test_maha = mahalanobis_scores(train_scaled, test_scaled)
    threshold = float(np.quantile(train_maha, TRAIN_QUANTILE))
    metrics = evaluate(y_test, test_maha, threshold)
    y_pred = metrics.pop("y_pred")
    results.append({"method": "mahalanobis", **metrics})
    curves["mahalanobis"] = (y_test, test_maha)
    score_bank["mahalanobis"] = (test_maha, y_pred, threshold)
    print(
        f"mahalanobis: AUROC={metrics['auroc']:.4f} F1={metrics['f1']:.4f} "
        f"P={metrics['precision']:.4f} R={metrics['recall']:.4f}"
    )

    best = max(results, key=lambda row: (row["auroc"], row["f1"]))
    best_scores, best_pred, best_threshold = score_bank[best["method"]]

    save_feature_box(x_train, x_test, y_test, feature_names, OUTPUT_DIR / "feature_box.png")
    save_pca(train_scaled, test_scaled, y_test, best_pred, OUTPUT_DIR / "pca.png")
    save_roc(curves, OUTPUT_DIR / "roc.png")
    save_score_hist(y_test, best_scores, best_threshold, OUTPUT_DIR / "score_hist.png", f"{best['method']} scores")
    save_confusion(y_test, best_pred, OUTPUT_DIR / "confusion.png", f"{best['method']} confusion")

    with (OUTPUT_DIR / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "true_label", "score", "pred_label"])
        for i, (label, score, pred) in enumerate(zip(y_test, best_scores, best_pred)):
            writer.writerow([i, int(label), f"{score:.6f}", int(pred)])

    payload = {
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "n_test_disease": int(y_test.sum()),
        "n_features": int(x_train.shape[1]),
        "feature_names": feature_names,
        "threshold_rule": f"train score quantile {TRAIN_QUANTILE}",
        "train_feature_mean": x_train.mean(axis=0).tolist(),
        "test_normal_mean": x_test[y_test == 0].mean(axis=0).tolist(),
        "test_disease_mean": x_test[y_test == 1].mean(axis=0).tolist(),
        "results": results,
        "best_method": best["method"],
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已写入 {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

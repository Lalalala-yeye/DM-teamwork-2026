"""仅用正常样本拟合和校准异常检测器，测试标签只参与最后的评估。"""

from __future__ import annotations

import csv
import json
import math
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
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "thyroid" / "train-set.csv"
TEST_PATH = ROOT / "thyroid" / "test-set.csv"
OUTPUT_DIR = ROOT / "outputs"
RANDOM_STATE = 0
PRIMARY = "isolation_forest"
ALPHA = 0.05
NAMES = {"isolation_forest": "Isolation Forest", "one_class_svm": "One-Class SVM",
         "lof": "LOF", "mahalanobis": "Mahalanobis"}
COLORS = ["#116483", "#bd541c", "#68813a", "#805395"]


def load_csv(path: Path, has_label: bool):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        header = next(reader)
        data = np.asarray(list(reader), dtype=float)
    names = [f"feature_{i}" for i in range(1, 7)]
    if header != names + (["label"] if has_label else []) or data.shape[1] != len(header):
        raise ValueError(f"{path} 的列名或特征顺序有误")
    if not np.isfinite(data).all():
        raise ValueError(f"{path} 有缺失或非有限值")
    if has_label and not np.isin(data[:, -1], [0, 1]).all():
        raise ValueError("测试标签应为 0 或 1")
    return data[:, :6], data[:, -1].astype(int) if has_label else None, names


def calibration_threshold(scores: np.ndarray, alpha: float) -> float:
    """正常校准分数的第 k 小值。严格大于阈值才报警，避免并列分数增加误报。"""
    k = math.ceil((len(scores) + 1) * (1 - alpha))
    if not 1 <= k <= len(scores):
        raise ValueError("当前校准集大小不支持该误报目标")
    return float(np.partition(scores, k - 1)[k - 1])


def fit_and_score(train: np.ndarray, test: np.ndarray):
    """仅接收特征。拟合、阈值校准、测试分别用互不重叠的数据行。"""
    fit, cal = train_test_split(train, test_size=0.25, random_state=RANDOM_STATE)
    scaler = StandardScaler().fit(fit)
    fit_z, cal_z, test_z = map(scaler.transform, (fit, cal, test))
    models = {
        PRIMARY: IsolationForest(n_estimators=300, random_state=RANDOM_STATE),
        "one_class_svm": OneClassSVM(kernel="rbf", gamma="scale", nu=0.05),
        "lof": LocalOutlierFactor(n_neighbors=35, novelty=True),
        "mahalanobis": EmpiricalCovariance(),
    }
    bank = {}
    for name, model in models.items():
        model.fit(fit_z)
        # 马氏距离平方越大越异常。其余模型返回正常分，取负后统一方向。
        if name == "mahalanobis":
            cal_scores = model.mahalanobis(cal_z)
            scores = model.mahalanobis(test_z)
        else:
            cal_scores = -model.score_samples(cal_z)
            scores = -model.score_samples(test_z)
        threshold = calibration_threshold(cal_scores, ALPHA)
        bank[name] = (scores, threshold)
        if name == PRIMARY:
            strict = calibration_threshold(cal_scores, 0.01)
    return bank, strict, fit_z, test_z


def evaluate(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predicted = scores > threshold
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "auroc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "false_positive_rate": float(fp / (tn + fp)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def save_curves(y, bank, output):
    for metric in ["roc", "pr"]:
        fig, ax = plt.subplots(figsize=(4.6, 3.6), layout="constrained")
        for (key, (scores, threshold)), color in zip(bank.items(), COLORS):
            result = evaluate(y, scores, threshold)
            if metric == "roc":
                x, z, _ = roc_curve(y, scores)
                value = result["auroc"]
                operating_point = result["false_positive_rate"], result["recall"]
            else:
                z, x, _ = precision_recall_curve(y, scores)
                value = result["average_precision"]
                operating_point = result["recall"], result["precision"]
            ax.plot(x, z, label=f"{NAMES[key]}  {value:.3f}", color=color, lw=1.5,
                    drawstyle="steps-post" if metric == "pr" else "default")
            if key == PRIMARY:
                ax.scatter(*operating_point, color=color, edgecolor="white", s=70, zorder=5)
        if metric == "roc":
            ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=0.8)
            ax.set(xlabel="False positive rate", ylabel="True positive rate")
        else:
            ax.axhline(y.mean(), ls="--", color="gray", lw=0.8)
            ax.set(xlabel="Recall", ylabel="Precision")
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.03))
        ax.legend(title="AUROC" if metric == "roc" else "Average precision",
                  loc="lower right" if metric == "roc" else "center left",
                  bbox_to_anchor=(1, 0) if metric == "roc" else (0, 0.35),
                  fontsize=9, frameon=False)
        fig.savefig(output / f"{metric}.png")
        plt.close(fig)


def save_diagnostics(train, test, fit_z, test_z, y, scores, threshold, output):
    normal, disease = COLORS[:2]
    pred = scores > threshold
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 4.6), layout="constrained")
    for i, ax in enumerate(axes.flat):
        groups = [train[:, i], test[y == 0, i], test[y == 1, i]]
        parts = ax.boxplot(groups, tick_labels=["Train", "Normal", "Disease"],
                           patch_artist=True, flierprops={"markersize": 2, "alpha": 0.45},
                           medianprops={"color": "black"})
        for box, color in zip(parts["boxes"], ["#aab2c1", normal, disease]):
            box.set_facecolor(color)
            box.set_alpha(0.65)
        ax.set_title(f"Feature {i + 1}", fontsize=11)
        ax.tick_params(labelsize=9)
    fig.savefig(output / "feature_box.png")
    plt.close(fig)

    pca = PCA(n_components=2).fit(fit_z)
    xy = pca.transform(test_z)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5), sharey=True, layout="constrained")
    for ax, labels, title in zip(axes, [y, pred], ["Observed", "Isolation Forest"]):
        for group, color, name in [(0, normal, "Normal"), (1, disease, "Disease")]:
            ax.scatter(*xy[labels == group].T, color=color, s=7, alpha=0.55, label=name)
        ax.set(title=title, xlabel=f"PC 1 ({pca.explained_variance_ratio_[0]:.0%})")
        ax.legend(fontsize=9, frameon=False, loc="upper left")
    axes[0].set_ylabel(f"PC 2 ({pca.explained_variance_ratio_[1]:.0%})")
    fig.savefig(output / "pca.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 3.2), layout="constrained")
    bins = np.histogram_bin_edges(scores, bins=36)
    ax.hist(scores[y == 0], bins=bins, color=normal, alpha=0.8, label="Normal")
    ax.hist(scores[y == 1], bins=bins, color=disease, alpha=0.8, label="Disease")
    ax.axvline(threshold, color="#213144", ls="--", label=f"Cutoff {threshold:.3f}")
    ax.set(xlabel="Isolation Forest anomaly score", ylabel="Count")
    ax.legend(frameon=False)
    fig.savefig(output / "score_hist.png")
    plt.close(fig)

    mat = confusion_matrix(y, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(3.6, 2.9), layout="constrained")
    ax.imshow(mat, cmap="Blues", vmin=0)
    ax.set_xticks([0, 1], ["Normal", "Disease"])
    ax.set_yticks([0, 1], ["Normal", "Disease"])
    ax.set(xlabel="Predicted", ylabel="Observed")
    for (i, j), count in np.ndenumerate(mat):
        ax.text(j, i, f"{count}\n{count / mat[i].sum():.1%}", ha="center", va="center",
                fontsize=12, color="white" if count > mat.max() / 2 else "#163350")
    fig.savefig(output / "confusion.png")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train, _, names = load_csv(TRAIN_PATH, has_label=False)
    test, labels, _ = load_csv(TEST_PATH, has_label=True)
    bank, strict, fit_z, test_z = fit_and_score(train, test)
    scores, threshold = bank[PRIMARY]
    predicted = (scores > threshold).astype(int)

    # 主模型和两档阈值已经固定，以下才使用测试标签。
    results = [{"method": key, **evaluate(labels, *pair)} for key, pair in bank.items()]
    low, high = np.percentile(train, [1, 99], axis=0)
    extreme = ((test < low) | (test > high)).any(axis=1)
    payload = {
        "false_positives_outside_p01_p99": int((extreme & (labels == 0) & (predicted == 1)).sum()),
        "true_negatives_outside_p01_p99": int((extreme & (labels == 0) & (predicted == 0)).sum()),
        "n_train": len(train), "n_fit": len(fit_z), "n_calibration": len(train) - len(fit_z),
        "n_test": len(test), "n_test_disease": int(labels.sum()),
        "feature_names": names, "primary_method": PRIMARY,
        "alpha": ALPHA, "threshold_rule": "score > calibration order statistic ceil((n+1)*(1-alpha))",
        "train_feature_median": np.median(train, axis=0).tolist(),
        "test_normal_median": np.median(test[labels == 0], axis=0).tolist(),
        "test_disease_median": np.median(test[labels == 1], axis=0).tolist(),
        "results": results,
        "sensitivity": {"method": PRIMARY, "alpha": 0.01, **evaluate(labels, scores, strict)},
    }
    with (OUTPUT_DIR / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["index", "true_label", "score", "pred_label"])
        for i, (label, score, pred) in enumerate(zip(labels, scores, predicted)):
            writer.writerow([i, label, score, pred])
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
    save_curves(labels, bank, OUTPUT_DIR)
    save_diagnostics(train, test, fit_z, test_z, labels, scores, threshold, OUTPUT_DIR)
    report = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    (OUTPUT_DIR / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

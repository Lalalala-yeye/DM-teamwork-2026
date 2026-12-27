"""任务一：图像无监督聚类。

把 Cluster/dataset 里的 600 张图分成 6 堆。聚类时不读取标签。
cluster_labels.json 只在最后计算 ARI、NMI 和准确率时使用。

运行（在「任务一」目录下）：

    pip install -r requirements.txt
    python cluster_images.py            # 有特征缓存时直接读取
    python cluster_images.py --refresh  # 忽略缓存，重新提取特征

除主实验外，还做一组检验，用来判断高准确率是否来自过拟合或标签泄漏：
留出验证、单次随机初始化、随机权重网络、灰度图、低分辨率像素和打乱标签。
结果写到 outputs/。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Cluster" / "dataset"
LABEL_PATH = ROOT / "Cluster" / "cluster_labels.json"
OUTPUT_DIR = ROOT / "outputs"

# 题目写明共 6 个类别，所以堆数直接设为 6。
N_CLUSTERS = 6
RANDOM_STATE = 0
N_HOLDOUT = 20
N_SINGLE_INIT = 50
N_RANDOM_NETS = 5
N_PERMUTATIONS = 100


def list_images(data_dir: Path) -> list[Path]:
    paths = sorted(p for p in data_dir.glob("*.png") if p.is_file())
    if not paths:
        raise FileNotFoundError(f"没有找到图片：{data_dir}")
    return paths


def load_labels(path: Path) -> dict[str, str]:
    return json.loads(path.read_text(encoding="utf-8"))


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """rgb 的取值范围是 0~1，形状为 (高, 宽, 3)。"""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = np.max(rgb, axis=-1)
    minc = np.min(rgb, axis=-1)
    delta = maxc - minc

    s = np.zeros_like(maxc)
    np.divide(delta, maxc, out=s, where=maxc != 0)

    rc = np.zeros_like(maxc)
    gc = np.zeros_like(maxc)
    bc = np.zeros_like(maxc)
    np.divide(maxc - r, delta, out=rc, where=delta != 0)
    np.divide(maxc - g, delta, out=gc, where=delta != 0)
    np.divide(maxc - b, delta, out=bc, where=delta != 0)

    h = np.zeros_like(maxc)
    h = np.where((maxc == r) & (delta != 0), (bc - gc) % 6.0, h)
    h = np.where((maxc == g) & (delta != 0), 2.0 + rc - bc, h)
    h = np.where((maxc == b) & (delta != 0), 4.0 + gc - rc, h)
    h = (h / 6.0) % 1.0
    return np.stack([h, s, np.clip(maxc, 0, 1)], axis=-1)


def extract_hsv_features(paths: list[Path], cache_path: Path) -> tuple[np.ndarray, list[str]]:
    """传统特征：把图片缩到 128，统计 HSV 颜色直方图。用作对照，不看标签。"""
    names = [p.name for p in paths]
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        if cached["names"].tolist() == names:
            print(f"使用已保存的颜色直方图：{cache_path.name}")
            return cached["X"], names

    features = []
    for index, path in enumerate(paths, start=1):
        with Image.open(path) as image:
            image = image.convert("RGB").resize((128, 128))
            hsv = rgb_to_hsv(np.asarray(image, dtype=np.float32) / 255.0)
        hist, _ = np.histogramdd(
            hsv.reshape(-1, 3),
            bins=(16, 8, 8),
            range=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
        )
        hist = hist.astype(np.float64).ravel()
        hist /= hist.sum() + 1e-12
        features.append(hist)
        if index % 100 == 0 or index == len(paths):
            print(f"颜色直方图 {index}/{len(paths)}")

    matrix = np.vstack(features)
    np.savez(cache_path, X=matrix, names=np.array(names))
    return matrix, names


def load_batch(paths: list[Path], gray: bool = False) -> torch.Tensor:
    """读取并预处理图片。gray=True 时去掉颜色，只保留亮度。"""
    steps = [transforms.Resize(256), transforms.CenterCrop(224)]
    if gray:
        steps.append(transforms.Grayscale(num_output_channels=3))
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
    preprocess = transforms.Compose(steps)
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(preprocess(image.convert("RGB")))
    return torch.stack(images)


@torch.no_grad()
def forward_features(model: torch.nn.Module, images: torch.Tensor) -> np.ndarray:
    """去掉分类层，输出 512 维特征。权重不更新。"""
    model.fc = torch.nn.Identity()
    model.eval()
    return torch.cat([model(batch) for batch in images.split(32)]).numpy().astype(np.float32)


def extract_pixel_features(paths: list[Path], size: int = 32) -> np.ndarray:
    """最简单的对照：缩成 32×32 后直接展开像素。"""
    features = []
    for path in paths:
        with Image.open(path) as image:
            small = image.convert("RGB").resize((size, size), Image.Resampling.BOX)
            features.append(np.asarray(small, dtype=np.float32).ravel() / 255.0)
    return np.vstack(features)


def count_duplicate_images(paths: list[Path]) -> int:
    """像素完全相同的多余图片数，用来排除重复样本造成的虚高。"""
    digests = set()
    for path in paths:
        with Image.open(path) as image:
            digests.add(hashlib.md5(image.convert("RGB").tobytes()).hexdigest())
    return len(paths) - len(digests)


def extract_resnet_features(paths: list[Path], cache_path: Path) -> tuple[np.ndarray, list[str]]:
    """用训练好的 ResNet18 把每张图变成 512 个数。权重冻结，不按标签训练。"""
    names = [p.name for p in paths]
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        if cached["names"].tolist() == names:
            print(f"使用已保存的 ResNet18 特征：{cache_path.name}")
            return cached["X"], names

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"提取 ResNet18 特征，设备：{device}")
    preprocess = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    model = model.to(device).eval()

    features = []
    batch_size = 32
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            images = []
            for path in batch_paths:
                with Image.open(path) as image:
                    images.append(preprocess(image.convert("RGB")))
            batch = torch.stack(images).to(device)
            features.append(model(batch).cpu().numpy())
            done = min(start + batch_size, len(paths))
            print(f"ResNet18 {done}/{len(paths)}")

    matrix = np.vstack(features).astype(np.float32)
    np.savez(cache_path, X=matrix, names=np.array(names))
    return matrix, names


def embed(features: np.ndarray, n_components: int = 50) -> np.ndarray:
    """标准化后用 PCA 降维。在全部图片上拟合，聚类没有单独的测试集。"""
    scaled = StandardScaler().fit_transform(features)
    n_components = min(n_components, scaled.shape[0] - 1, scaled.shape[1])
    return PCA(n_components=n_components, random_state=RANDOM_STATE).fit_transform(scaled)


def silhouette_over_k(features: np.ndarray, k_min: int = 2, k_max: int = 10) -> dict[int, float]:
    """只用轮廓系数试不同的 K。这个过程不读取标签。"""
    scores = {}
    for k in range(k_min, k_max + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(features)
        scores[k] = float(silhouette_score(features, labels))
        print(f"轮廓系数 K={k}: {scores[k]:.4f}")
    return scores


def run_clustering(features: np.ndarray) -> dict[str, np.ndarray]:
    kmeans = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=RANDOM_STATE)
    agglomerative = AgglomerativeClustering(n_clusters=N_CLUSTERS, linkage="ward")
    return {
        "kmeans": kmeans.fit_predict(features),
        "agglomerative": agglomerative.fit_predict(features),
    }


def match_clusters(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, dict[int, str]]:
    """簇编号和类别名没有对应关系，用匈牙利算法做一一配对后再算准确率。"""
    classes = np.unique(y_true)
    pred_ids = np.unique(y_pred)
    cost = np.zeros((len(pred_ids), len(classes)), dtype=np.int64)
    for i, pred_id in enumerate(pred_ids):
        for j, class_name in enumerate(classes):
            cost[i, j] = -np.sum((y_pred == pred_id) & (y_true == class_name))
    rows, cols = linear_sum_assignment(cost)
    mapping = {int(pred_ids[row]): str(classes[col]) for row, col in zip(rows, cols)}
    matched = np.array([mapping[int(pred_id)] for pred_id in y_pred])
    return matched, mapping


def evaluate(features: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    matched, mapping = match_clusters(y_true, y_pred)
    return {
        "acc": float(np.mean(matched == y_true)),
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "silhouette": float(silhouette_score(features, y_pred)),
        "calinski_harabasz": float(calinski_harabasz_score(features, y_pred)),
        "davies_bouldin": float(davies_bouldin_score(features, y_pred)),
        "mapping": {str(cluster_id): class_name for cluster_id, class_name in mapping.items()},
        "matched": matched,
    }


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    matched, _ = match_clusters(y_true, y_pred)
    return float(np.mean(matched == y_true))


def summarize(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    return {
        "runs": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def holdout_accuracy(features: np.ndarray, y_true: np.ndarray, n_repeats: int = N_HOLDOUT) -> dict:
    """随机取一半图片拟合标准化、PCA 和 K-Means，再把另一半分到最近的中心。

    准确率只在没有参与拟合的 300 张图上计算。
    """
    scores = []
    for seed in range(n_repeats):
        order = np.random.default_rng(seed).permutation(len(features))
        fit, held = order[: len(order) // 2], order[len(order) // 2 :]
        scaler = StandardScaler().fit(features[fit])
        pca = PCA(n_components=50, random_state=RANDOM_STATE).fit(scaler.transform(features[fit]))
        kmeans = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=seed)
        kmeans.fit(pca.transform(scaler.transform(features[fit])))
        predicted = kmeans.predict(pca.transform(scaler.transform(features[held])))
        scores.append(clustering_accuracy(y_true[held], predicted))
    return summarize(scores)


def run_checks(
    paths: list[Path],
    y_true: np.ndarray,
    resnet_features: np.ndarray,
    hsv_features: np.ndarray,
    resnet_kmeans_pred: np.ndarray,
) -> dict:
    """检验高准确率是否来自过拟合、标签泄漏或某个偶然设置。"""

    def kmeans_accuracy(features: np.ndarray) -> float:
        return clustering_accuracy(y_true, run_clustering(embed(features))["kmeans"])

    pixel_features = extract_pixel_features(paths)
    images = load_batch(paths)
    random_net = []
    for seed in range(N_RANDOM_NETS):
        torch.manual_seed(seed)
        random_net.append(kmeans_accuracy(forward_features(models.resnet18(weights=None), images)))
    pretrained = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    gray_features = forward_features(pretrained, load_batch(paths, gray=True))

    embedded = embed(resnet_features)
    single_init = [
        clustering_accuracy(
            y_true, KMeans(n_clusters=N_CLUSTERS, n_init=1, random_state=seed).fit_predict(embedded)
        )
        for seed in range(N_SINGLE_INIT)
    ]
    permuted = [
        clustering_accuracy(np.random.default_rng(seed).permutation(y_true), resnet_kmeans_pred)
        for seed in range(N_PERMUTATIONS)
    ]

    # 每张图到最近异类样本与最近同类样本的距离之比，大于 1 表示最近邻一定同类。
    distances = np.linalg.norm(embedded[:, None] - embedded[None], axis=-1)
    np.fill_diagonal(distances, np.inf)
    same = y_true[:, None] == y_true[None]
    ratio = np.where(same, np.inf, distances).min(axis=1) / np.where(same, distances, np.inf).min(axis=1)

    checks = {
        "duplicate_images": count_duplicate_images(paths),
        "holdout_resnet18": holdout_accuracy(resnet_features, y_true),
        "holdout_hsv": holdout_accuracy(hsv_features, y_true),
        "holdout_pixels32": holdout_accuracy(pixel_features, y_true),
        "single_init_resnet18": {
            **summarize(single_init),
            "share_perfect": float(np.mean(np.asarray(single_init) == 1.0)),
        },
        "resnet18_without_pca": clustering_accuracy(
            y_true,
            KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=RANDOM_STATE).fit_predict(resnet_features),
        ),
        "resnet18_gray": kmeans_accuracy(gray_features),
        "random_weight_resnet18": summarize(random_net),
        "pixels32": kmeans_accuracy(pixel_features),
        "permuted_labels": summarize(permuted),
        "min_inter_intra_neighbor_ratio": float(ratio.min()),
    }
    for name, value in checks.items():
        print(f"检验 {name}: {value}")
    return checks


def save_silhouette_plot(scores: dict[int, float], path: Path) -> None:
    ks = sorted(scores)
    plt.figure(figsize=(6, 4))
    plt.plot(ks, [scores[k] for k in ks], marker="o")
    plt.axvline(N_CLUSTERS, color="gray", linestyle="--", label=f"K={N_CLUSTERS}")
    plt.xlabel("K")
    plt.ylabel("Silhouette")
    plt.title("Silhouette over K (ResNet18, no labels)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_tsne_plot(embedding: np.ndarray, colors: np.ndarray, title: str, path: Path) -> None:
    plt.figure(figsize=(7, 6))
    for name in np.unique(colors):
        mask = colors == name
        plt.scatter(embedding[mask, 0], embedding[mask, 1], s=12, label=str(name))
    plt.title(title)
    plt.legend(markerscale=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_confusion_plot(y_true: np.ndarray, matched: np.ndarray, title: str, path: Path) -> None:
    class_names = sorted(np.unique(y_true))
    matrix = confusion_matrix(y_true, matched, labels=class_names)
    plt.figure(figsize=(6, 5))
    plt.imshow(matrix, cmap="Blues")
    plt.title(title)
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    plt.yticks(range(len(class_names)), class_names)
    plt.xlabel("Matched cluster")
    plt.ylabel("True label")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            plt.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_error_grid(
    paths: list[Path],
    names: list[str],
    y_true: np.ndarray,
    matched: np.ndarray,
    path: Path,
    limit: int = 12,
) -> list[str]:
    path_by_name = {image_path.name: image_path for image_path in paths}
    wrong = [i for i, name in enumerate(names) if y_true[i] != matched[i]]
    chosen = wrong[:limit]
    if not chosen:
        return []

    columns = 4
    rows = int(np.ceil(len(chosen) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.4, rows * 2.6))
    axes = np.atleast_1d(axes).ravel()
    for axis in axes:
        axis.axis("off")
    for axis, index in zip(axes, chosen):
        with Image.open(path_by_name[names[index]]) as image:
            axis.imshow(image.convert("RGB").resize((160, 160)))
        axis.set_title(f"true {y_true[index]}\ncluster {matched[index]}", fontsize=8)
        axis.axis("off")
    fig.suptitle("ResNet18 K-Means mismatches")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [names[index] for index in chosen]


def save_assignments(
    path: Path,
    names: list[str],
    y_pred: np.ndarray,
    matched: np.ndarray,
    y_true: np.ndarray,
) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["filename", "cluster_id", "matched_label", "true_label"])
        for name, cluster_id, matched_label, true_label in zip(names, y_pred, matched, y_true):
            writer.writerow([name, int(cluster_id), matched_label, true_label])


def main() -> None:
    parser = argparse.ArgumentParser(description="任务一：图像无监督聚类")
    parser.add_argument("--refresh", action="store_true", help="忽略缓存，重新提取特征")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.refresh:
        for name in ("resnet18_features.npz", "hsv_features.npz"):
            (OUTPUT_DIR / name).unlink(missing_ok=True)
    paths = list_images(DATA_DIR)
    print(f"读取 {len(paths)} 张图片。聚类阶段不使用标签，K={N_CLUSTERS}。")

    resnet_features, names = extract_resnet_features(paths, OUTPUT_DIR / "resnet18_features.npz")
    hsv_features, hsv_names = extract_hsv_features(paths, OUTPUT_DIR / "hsv_features.npz")
    if hsv_names != names:
        raise RuntimeError("两种特征的文件名顺序不一致")

    print("标准化并做 PCA。")
    resnet_embedded = embed(resnet_features)
    hsv_embedded = embed(hsv_features)

    print("在 ResNet18 特征上扫描 K，只看轮廓系数。")
    silhouette_scores = silhouette_over_k(resnet_embedded)
    best_k = max(silhouette_scores, key=silhouette_scores.get)
    print(f"轮廓系数最高的是 K={best_k}。题目指定 6 类，最终仍使用 K={N_CLUSTERS}。")
    save_silhouette_plot(silhouette_scores, OUTPUT_DIR / "silhouette_k.png")

    feature_sets = {
        "resnet18": resnet_embedded,
        "hsv": hsv_embedded,
    }
    algorithm_names = {
        "kmeans": "K-Means",
        "agglomerative": "Agglomerative",
    }

    # 标签从这里才开始使用，并且只用于打分和画图。
    true_labels = load_labels(LABEL_PATH)
    y_true = np.array([true_labels[name] for name in names])

    results = []
    resnet_kmeans_pred = None
    resnet_kmeans_matched = None
    for feature_name, embedded in feature_sets.items():
        predictions = run_clustering(embedded)
        for algorithm, y_pred in predictions.items():
            metrics = evaluate(embedded, y_true, y_pred)
            matched = metrics.pop("matched")
            record = {
                "feature": feature_name,
                "algorithm": algorithm,
                **metrics,
            }
            results.append(record)
            title = f"{feature_name} {algorithm_names[algorithm]}"
            print(
                f"{title}: ACC={record['acc']:.4f} ARI={record['ari']:.4f} "
                f"NMI={record['nmi']:.4f} Silhouette={record['silhouette']:.4f}"
            )
            save_confusion_plot(
                y_true,
                matched,
                title,
                OUTPUT_DIR / f"confusion_{feature_name}_{algorithm}.png",
            )
            if feature_name == "resnet18" and algorithm == "kmeans":
                resnet_kmeans_pred = y_pred
                resnet_kmeans_matched = matched

    print("检验高准确率是否来自过拟合或泄漏。")
    checks = run_checks(paths, y_true, resnet_features, hsv_features, resnet_kmeans_pred)

    print("计算 t-SNE。")
    tsne = TSNE(n_components=2, random_state=RANDOM_STATE, init="pca", perplexity=30, max_iter=1000)
    resnet_tsne = tsne.fit_transform(resnet_embedded)
    save_tsne_plot(
        resnet_tsne,
        resnet_kmeans_pred.astype(str),
        "t-SNE colored by K-Means cluster",
        OUTPUT_DIR / "tsne_resnet18_kmeans.png",
    )
    save_tsne_plot(
        resnet_tsne,
        y_true,
        "t-SNE colored by true label",
        OUTPUT_DIR / "tsne_resnet18_true.png",
    )

    error_names = save_error_grid(
        paths,
        names,
        y_true,
        resnet_kmeans_matched,
        OUTPUT_DIR / "errors_resnet18_kmeans.png",
    )
    save_assignments(
        OUTPUT_DIR / "assignments_resnet18_kmeans.csv",
        names,
        resnet_kmeans_pred,
        resnet_kmeans_matched,
        y_true,
    )

    payload = {
        "n_images": len(paths),
        "n_clusters": N_CLUSTERS,
        "silhouette_by_k_resnet18": {str(k): score for k, score in silhouette_scores.items()},
        "results": results,
        "resnet18_kmeans_errors": error_names,
        "checks": checks,
    }
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"结果已写入 {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

# 任务一：图像无监督聚类

600 张图混在同一个文件夹里，分成 6 类。聚类过程不使用标签；`cluster_labels.json` 只在最后评估时使用。

评分对应四部分：问题形式化、图像特征、聚类算法、效果评估。

## 数据

```text
任务一/
  Cluster/
    dataset/            # 001.png ~ 600.png，均为 1024×1024 RGB
    cluster_labels.json # 文件名 -> 类别名，仅用于评估
```

6 类各 100 张：`cable`、`transistor`、`leather`、`pill`、`bottle`、`tile`。

图像没有按类别分子文件夹。标签键是 `001.png` 这种文件名，预测结果必须按文件名对齐，不能按读入顺序假设。

## 问题形式化

样本集合 \(X=\{x_1,\ldots,x_{600}\}\)，\(x_i\) 是一张 RGB 图。目标是在不使用标签的前提下，得到划分 \(\{C_1,\ldots,C_6\}\)，使同一簇内图像更相似、不同簇更不相似。

簇编号和真实类别名没有预设对应关系。算准确率之前，要用匈牙利算法做最优匹配。

K = 6 来自题目说明（共 6 个类别），不是从标签里统计出来的。调参只用轮廓系数等内部指标，标签留到最终一次评估。

## 实现流程

```text
读取 dataset/*.png
    ↓
缩放到 224，用预训练 ResNet18 提取 512 维特征（冻结权重）
    ↓
StandardScaler → PCA(50)
    ↓
K-Means(K=6)，并用层次聚类做对照
    ↓
内部指标；再用 cluster_labels.json 计算 ARI / NMI / ACC
    ↓
t-SNE、混淆矩阵、错例
```

不要直接用 \(1024\times1024\times3\) 像素聚类，维度约 300 万，计算量大。缩小到 \(32\times32\) 的像素只作为对照，用来衡量数据难度。

## 环境

```bash
pip install torch torchvision scikit-learn pillow matplotlib numpy scipy
```

```bash
python cluster_images.py            # 有特征缓存时直接读取
python cluster_images.py --refresh  # 忽略缓存，重新提取特征
```

CPU 可运行，完整运行通常需要几分钟。

## 1. 读取数据

只读取 `Cluster/dataset` 下的 `.png`。跳过 `__MACOSX`、`.DS_Store`。

```python
import json
from pathlib import Path

root = Path(__file__).resolve().parent / "Cluster"
paths = sorted((root / "dataset").glob("*.png"))
labels = json.loads((root / "cluster_labels.json").read_text(encoding="utf-8"))
# labels["001.png"] == "transistor" 等，评估前不要参与聚类
```

## 2. 提取图像特征

主方法用 ImageNet 预训练 ResNet18，去掉最后的分类层，取全局池化后的 512 维向量。这里它是特征提取器，不要接 6 类全连接层，也不要用标签微调。

```python
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

class ImagePaths(Dataset):
    def __init__(self, paths):
        self.paths = paths
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return preprocess(img), self.paths[i].name

device = "cuda" if torch.cuda.is_available() else "cpu"
backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
backbone.fc = torch.nn.Identity()
backbone = backbone.to(device).eval()

feats, names = [], []
loader = DataLoader(ImagePaths(paths), batch_size=32, shuffle=False)
with torch.no_grad():
    for batch, batch_names in loader:
        feats.append(backbone(batch.to(device)).cpu())
        names.extend(batch_names)
X = torch.cat(feats).numpy()  # (600, 512)
```

对照一条传统特征，方便在报告里说明特征选择：缩放到 128，提取 HSV 颜色直方图，可选再拼接 HOG 或 LBP，然后同样做标准化和 PCA。`leather` 与 `tile` 都是纹理，`cable` 与 `transistor` 都是零件，这两对最容易混，错例分析可以重点看它们。

## 3. 降维与聚类

先标准化，再用 PCA 降到约 50 维，然后聚类。全部 600 张一起拟合标准化和 PCA。聚类没有训练/测试划分，这一步可以用全部样本；不能用标签选择模型或选择 K。

```python
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering

Z = PCA(n_components=50, random_state=0).fit_transform(StandardScaler().fit_transform(X))

kmeans = KMeans(n_clusters=6, n_init=20, random_state=0)
pred_km = kmeans.fit_predict(Z)

pred_agg = AgglomerativeClustering(n_clusters=6, linkage="ward").fit_predict(Z)
```

主方法用 K-Means：题目给定 6 类，每类数量接近，CNN 特征里类间通常比较分离。层次聚类（Ward）不依赖随机初始中心，用来对照。可以用轮廓系数或手肘法检查 K=6 是否合理，作为报告里的依据，而不是改用标签挑 K。

## 4. 评估

内部指标不使用标签，用来比较特征和算法：

- 轮廓系数 Silhouette，越高越好
- Calinski–Harabasz，越高越好
- Davies–Bouldin，越低越好

外部指标只用标签打分：

- ARI、NMI
- 匈牙利匹配后的准确率 ACC。簇编号和类别名对不上，不能直接比较 `pred == label`

```python
import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
    confusion_matrix,
)
from scipy.optimize import linear_sum_assignment

y_true = np.array([labels[n] for n in names])

def cluster_accuracy(y_true, y_pred):
    classes = np.unique(y_true)
    pred_ids = np.unique(y_pred)
    cost = np.zeros((len(pred_ids), len(classes)))
    for i, p in enumerate(pred_ids):
        for j, c in enumerate(classes):
            cost[i, j] = -np.sum((y_pred == p) & (y_true == c))
    row, col = linear_sum_assignment(cost)
    mapping = {pred_ids[r]: classes[c] for r, c in zip(row, col)}
    matched = np.array([mapping[p] for p in y_pred])
    acc = np.mean(matched == y_true)
    return acc, matched

acc, matched = cluster_accuracy(y_true, pred_km)
print("ARI", adjusted_rand_score(y_true, pred_km))
print("NMI", normalized_mutual_info_score(y_true, pred_km))
print("ACC", acc)
print("Silhouette", silhouette_score(Z, pred_km))
print(confusion_matrix(y_true, matched, labels=np.unique(y_true)))
```

再画两张 t-SNE：一张按聚类结果着色，一张按真实标签着色。从匹配后的混淆矩阵里挑分错的图片放进报告，说明是纹理相似还是零件外形相似。

```python
from sklearn.manifold import TSNE
emb = TSNE(n_components=2, random_state=0, init="pca").fit_transform(Z)
```

## 5. 检验是否过拟合

ResNet18 + K-Means 的准确率是 1.000，因此脚本会额外做一组检验，结果在 `outputs/metrics.json` 的 `checks` 中：

| 检验 | 平均 ACC |
| --- | --- |
| 300 张拟合、另外 300 张评估，重复 20 次 | 1.000 |
| 32×32 像素，同样留出 300 张，重复 20 次 | 1.000 |
| 输入转为灰度 | 1.000 |
| 随机权重 ResNet18，5 个种子 | 0.995 |
| 只用一组初始中心，50 个种子 | 0.981（最低 0.755） |
| 打乱标签，100 次 | 0.211 |

聚类没有使用标签，网络也没有在本数据上训练。高准确率来自数据本身：每类都是同一种物体，视角、背景和光照基本固定。它不能说明 ResNet18 优于简单像素特征。



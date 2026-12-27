# 任务二：图像异常检测

对 `hazelnut` 和 `zipper` 分别做异常检测。主方法只使用训练集中的正常样本学习“正常外观”，测试图偏离正常模式的程度作为异常分数。

`train/bad` 只用于挑选判定阈值。`image_anomaly_labels.json` 只在最后评估时使用。

评分对应四部分：问题形式化、图像特征、异常检测模型、效果评估。

## 数据

```text
任务二/
  Image_Anomaly_Detection/
    hazelnut/train/good/   # 200 张正常
    hazelnut/train/bad/    # 50 张异常
    hazelnut/test/         # 55 张，含正常与异常
    zipper/train/good/     # 200 张正常
    zipper/train/bad/      # 50 张异常
    zipper/test/           # 47 张，含正常与异常
    image_anomaly_labels.json
```

图像均为 `1024×1024`。hazelnut 是 RGB，zipper 是灰度图，读入后统一转成 RGB。标签键是 `hazelnut/test/001.png` 这种相对路径。

## 问题形式化

对类别 \(c\)，正常训练集为 \(\mathcal X_c^{+}\)。目标是学习打分函数 \(s_c(x)\)，分数越高越像异常。再选阈值 \(\tau_c\)，当 \(s_c(x)\ge\tau_c\) 时判为异常。

两个类别外观完全不同，因此分别建模，不把 hazelnut 和 zipper 混在一起。

## 实现流程

```text
读取 train/good、train/bad、test
    ↓
冻结 ResNet18
    ├─ 全局 512 维特征
    └─ layer2 + layer3 的 14×14 patch 特征
    ↓
主方法：PatchCore 风格记忆库 + 最近邻距离
对照：全局特征 kNN、Isolation Forest
    ↓
5 折交叉拟合给 train/good 打分，与 train/bad 一起按最大 F1 选阈值
    ↓
用全部 train/good 重新建模
    ↓
测试集计算 AUROC / AUPRC / Precision / Recall / F1，5 个随机种子取均值和标准差
```

不要直接用原始像素做距离。划痕、裂纹、孔洞往往只占图像的一小块，全局向量容易把局部缺陷平均掉。

图像直接缩放到 224×224，不做中心裁剪，因为 zipper 的部分缺陷位于布带边缘。

## 为什么要交叉拟合

已经进入记忆库的正常图再给自己打分时，会匹配到自身，分数偏低，阈值也随之偏低。hazelnut 的全局 kNN 用这种阈值会误报 17 张测试图；改用未见过这些图的模型打分后，误报降到 1 张。两种阈值的结果都写在 `outputs/metrics.json` 中，分别是 `naive_threshold_summary` 和 `summary`。

## 环境

```bash
pip install -r requirements.txt
python detect_anomaly.py
```

CPU 可运行。首次提取特征通常需要几分钟，之后会读取 `outputs/` 里的缓存；预处理方式改变时缓存自动失效。


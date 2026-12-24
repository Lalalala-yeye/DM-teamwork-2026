# 任务四：无监督疾病判断

训练集全部为不患病样本。模型只学习正常样本的规律，测试时把偏离正常分布的点判为患病。

测试集标签只在最后评估时使用。

评分对应四部分：问题形式化、无监督方法选择、模型实现、效果评估。

## 数据

```text
任务四/
  thyroid/
    train-set.csv    # 1839 条，6 维特征，无标签，全部正常
    test-set.csv     # 1933 条，6 维特征 + label（0 正常，1 患病）
```

特征已经过脱敏，名称是 `feature_1` 到 `feature_6`。训练集 1839 + 测试集 1933 = 3772。

## 问题形式化

训练集 \(\mathcal X^{+}=\{x_i\}_{i=1}^{1839}\)，\(x_i\in\mathbb R^6\)，全部来自正常类。目标是学习正常分布，对测试样本给出异常分数 \(s(x)\)。分数超过阈值则判为患病。

这是单类学习 /  novelty detection：训练阶段看不到患病样本。

## 实现流程

```text
读取 train-set.csv / test-set.csv
    ↓
分析 6 维特征：患病样本在 feature_2 上明显偏高
    ↓
只用训练集拟合 StandardScaler
    ↓
Isolation Forest 为主方法
对照：One-Class SVM、LOF、Mahalanobis 距离
    ↓
阈值取训练集异常分数的 95% 分位数
    ↓
测试集 AUROC / AUPRC / Precision / Recall / F1
```

不要用测试标签调阈值。阈值只能由训练集正常分数决定。

## 环境

```bash
pip install -r requirements.txt
python detect_thyroid.py
```

## 报告里写什么

1. **形式化**：训练只有正常样本，患病对应离群点。
2. **方法选择**：为什么用 Isolation Forest；另外三种方法各自假设什么。
3. **实现**：标准化、打分、用训练集分位数定阈值。
4. **评估**：类别不平衡，不能只看准确率；要报告 AUROC、召回率、精确率和混淆矩阵，并解释假阳性来源。

数字以自己跑出来的 `outputs/metrics.json` 为准。

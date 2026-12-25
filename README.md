# 数据挖掘导论 2026 大作业

四个必做任务的代码分别在 `任务一` 到 `任务四`。每个目录都有 README，写明环境、数据路径和运行命令。

## 环境

```bash
pip install numpy scipy scikit-learn matplotlib pillow torch torchvision
```

CPU 可以运行。任务一和任务二第一次提取图像特征需要几分钟，之后会读取缓存。

## 运行

```bash
cd 任务一
python cluster_images.py

cd ../任务二
python detect_anomaly.py

cd ../任务三
python forecast_co2.py

cd ../任务四
python detect_thyroid.py
```

结果分别写到各任务的 `outputs/`。报告用图已复制到 `figures/`。

## 任务三和任务四的复现与测试

两项实验均在 Python 3.12 和 CPU 上验证。若只运行这两项，可在仓库根目录按下列命令安装依赖和运行测试。

```bash
python -m pip install -r 任务三/requirements.txt -r 任务四/requirements.txt
python -B -m unittest discover -s 任务三 -v
python -B -m unittest discover -s 任务四 -v
```

- [任务三运行说明与误差分析](任务三/README.md) · [验证与测试指标](任务三/outputs/metrics.json)
- [任务四运行说明与阈值分析](任务四/README.md) · [测试指标和混淆矩阵](任务四/outputs/metrics.json)

## 报告

[报告预览](course_report.pdf)由 [LaTeX 源文件](course_report.tex)生成。仓库版本使用 XeLaTeX、BibTeX 和 Windows 中文字体，可在根目录运行 `build-course-report.bat`。提交前需填写真实姓名和学号并核实分工比例。

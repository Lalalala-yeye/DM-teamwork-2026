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

## 报告

`course_report.tex` 使用 XeLaTeX 编译：

```bat
build-course-report.bat
```

提交前请填写作者姓名、学号和真实分工。

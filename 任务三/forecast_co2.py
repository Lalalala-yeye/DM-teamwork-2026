"""过去 12 次、每次 21 个指标，滚动预测 10 分钟后的 CO2 浓度。"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "weather.csv"
OUTPUT_DIR = ROOT / "outputs"
WINDOW = 12
STEP = timedelta(minutes=10)
TRAIN_RATIO = 0.8
RANDOM_STATE = 0
CANDIDATES = ("ridge", "hist_gbrt", "mlp")
NAMES = {"persistence": "Persistence", "co2_only": "CO2 only", "ridge": "Ridge",
         "hist_gbrt": "Boosting", "mlp": "MLP"}


def load_weather(path: Path) -> tuple[list[str], np.ndarray, list[datetime]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        header = next(reader)
        rows = list(reader)
    if len(header) != 22 or header[-1] != "CO2 (ppm)":
        raise ValueError("应有时间戳和 21 项指标，末列须为 CO2 (ppm)")
    times = [datetime.strptime(row[0], "%Y/%m/%d %H:%M") for row in rows]
    values = np.array([[float(cell) if cell else np.nan for cell in row[1:]] for row in rows])
    values[values == -9999] = np.nan
    return header[1:], values, times


def make_windows(values: np.ndarray, times: list[datetime], window: int = WINDOW):
    """仅保留 12 个完整历史点和一个已观测目标。返回目标在原 CSV 中的行索引。"""
    if len(values) != len(times) or len(times) <= window:
        raise ValueError("观测数与时间戳不匹配或历史不足")
    keep = [0]
    for i in range(1, len(times)):
        if times[i] < times[i - 1]:
            raise ValueError("时间戳逆序，无法按时间划分")
        if times[i] == times[i - 1]:
            if not np.array_equal(values[i], values[i - 1], equal_nan=True):
                raise ValueError(f"同一时刻有不同读数：{times[i]}")
            continue
        keep.append(i)

    idx = np.asarray(keep)
    data = values[idx]
    # 每个样本跨 12 个相邻间隔。既检查历史内部，也检查历史与目标之间的间隔。
    gaps = np.array([times[b] - times[a] != STEP for a, b in zip(keep, keep[1:])])
    rolling = np.lib.stride_tricks.sliding_window_view
    continuous = ~rolling(gaps, window).any(axis=1)
    complete = rolling(np.isfinite(data[:-1]).all(axis=1), window).all(axis=1)
    target = data[window:, -1]
    valid = continuous & complete & np.isfinite(target)
    hist = rolling(data[:-1], window, axis=0).transpose(0, 2, 1)
    info = {
        "duplicate_rows": len(values) - len(idx),
        "time_gaps": int(gaps.sum()),
        "windows_crossing_gap": int((~continuous).sum()),
        "windows_missing_data": int((continuous & ~valid).sum()),
    }
    return hist[valid].reshape(valid.sum(), window * data.shape[1]), target[valid], idx[window:][valid], info


def forecast(x_train, y_train, x_next):
    """所有模型只能见到当前切分的训练标签，x_next 含每次预测前已观测的历史。"""
    scaler = StandardScaler()
    train = scaler.fit_transform(x_train)
    query = scaler.transform(x_next)
    last = x_next[:, -1]
    delta = y_train - x_train[:, -1]
    pred = {"persistence": last}

    # 仅用 CO2 的回归作为消融对照，与全部指标的 Ridge 使用相同正则化。
    for name, cols in [("co2_only", slice(20, None, 21)), ("ridge", slice(None))]:
        ridge = Ridge(alpha=1.0).fit(train[:, cols], y_train)
        pred[name] = ridge.predict(query[:, cols])

    # 非线性模型学习相邻两次观测的增量，减弱绝对浓度的季节漂移。
    def with_changes(raw, z):
        history = raw.reshape(len(z), WINDOW, 21)
        return np.column_stack((z, history[:, -1] - history[:, -2],
                                history[:, -1] - history[:, -4]))

    trees = HistGradientBoostingRegressor(
        max_leaf_nodes=15, learning_rate=0.06, max_iter=120, l2_regularization=1,
        early_stopping=False, random_state=RANDOM_STATE,
    ).fit(with_changes(x_train, train), delta)
    pred["hist_gbrt"] = last + trees.predict(with_changes(x_next, query))

    mlp = MLPRegressor(hidden_layer_sizes=(128, 64), random_state=RANDOM_STATE)
    for _ in range(20):  # 固定轮数，避免使用随机验证集提前停止。
        mlp.partial_fit(train, delta)
    pred["mlp"] = last + mlp.predict(query)
    return pred


def metrics(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
        "r2": float(r2_score(y_true, y_pred)),
    }


def experiment(x, y):
    # 前 80% 的末 1/5 做顺序验证，再用前 80% 重新拟合。对照组不参与选模。
    split = int(len(x) * TRAIN_RATIO)
    fit_end = int(split * 0.8)
    val = forecast(x[:fit_end], y[:fit_end], x[fit_end:split])
    validation = {k: metrics(y[fit_end:split], v)["rmse"] for k, v in val.items()}
    chosen = min(CANDIDATES, key=validation.get)
    predictions = forecast(x[:split], y[:split], x[split:])
    rows = [{"model": k, **metrics(y[split:], v)} for k, v in predictions.items()]
    info = {"n_train": split, "n_test": len(x) - split, "n_fit": fit_end,
            "n_validation": split - fit_end, "validation_rmse": validation,
            "best_model": chosen, "selection": "minimum chronological validation RMSE among full-feature models",
            "results": rows}
    return predictions, info


def save_plots(times, actual, predictions, info, output):
    chosen = info["best_model"]
    name = NAMES[chosen]
    estimate = predictions[chosen]
    base = predictions["persistence"]
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "savefig.dpi": 200})
    blue, orange, ink = "#146681", "#be541d", "#223249"
    sl = slice(-432, None)
    fig, (ax, err) = plt.subplots(2, 1, figsize=(6.4, 3.8), sharex=True,
                                  height_ratios=[2, 1], layout="constrained")
    ax.plot(times[sl], actual[sl], color=ink, label="Observed", lw=1.5)
    ax.plot(times[sl], estimate[sl], color=orange, label=name, lw=1.0)
    ax.set_ylabel("CO₂ (ppm)")
    ax.legend(frameon=False, ncols=2, loc="upper right")
    err.axhline(0, color=ink, lw=0.7)
    err.plot(times[sl], (estimate - actual)[sl], color=blue, lw=0.9)
    err.set_ylabel("Error (ppm)")
    err.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    err.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d\n%H:%M"))
    for axis in (ax, err):
        axis.grid(axis="y", alpha=0.25)
        axis.margins(x=0, y=0.12)
    fig.savefig(output / "forecast_curve.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.4, 3.5), layout="constrained")
    ax.scatter(actual, estimate, s=6, color=blue, alpha=0.28)
    limits = [min(actual.min(), estimate.min()), max(actual.max(), estimate.max())]
    ax.plot(limits, limits, ls="--", lw=1, color=orange)
    ax.set(xlabel="Observed CO₂ (ppm)", ylabel=f"{name} forecast (ppm)")
    fig.savefig(output / "scatter_best.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.4, 3), layout="constrained")
    bins = np.histogram_bin_edges(np.r_[base - actual, estimate - actual], bins=65)
    ax.hist(base - actual, bins=bins, label="Persistence", color="#aac4d1")
    ax.hist(estimate - actual, bins=bins, histtype="step", lw=1.7, label=name, color=orange)
    ax.set(xlabel="Forecast minus observation (ppm)", ylabel="Count")
    ax.legend(frameon=False)
    fig.savefig(output / "residual_best.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.3), layout="constrained")
    rows = info["results"]
    x = np.arange(len(rows))
    for key, shift, color in [("mae", -0.18, blue), ("rmse", 0.18, orange)]:
        bars = ax.bar(x + shift, [r[key] for r in rows], 0.36, label=key.upper(), color=color)
        ax.bar_label(bars, fmt="%.2f", fontsize=9)
    ax.set_xticks(x, [NAMES[r["model"]] for r in rows])
    ax.set_ylabel("Test error (ppm)")
    ax.margins(y=0.25)
    ax.legend(ncols=2, frameon=False)
    fig.savefig(output / "metric_bars.png")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    columns, raw, times = load_weather(DATA_PATH)
    x, y, indices, quality = make_windows(raw, times)
    with threadpool_limits(limits=1):
        predictions, info = experiment(x, y)
    split = info["n_train"]
    test_times = [times[i] for i in indices[split:]]
    actual = y[split:]
    save_plots(test_times, actual, predictions, info, OUTPUT_DIR)

    # 按实际变化大小分组，只用于事后分析误差。
    jump = np.abs(actual - predictions["persistence"]) >= 5
    errors = np.abs(predictions[info["best_model"]] - actual)
    payload = {
        "n_rows": len(raw), "n_features": len(columns), "window": WINDOW, "n_windows": len(x),
        "missing": {col: int(n) for col, n in zip(columns, np.isnan(raw).sum(0)) if n},
        **quality, **info,
        "validation_start": str(times[indices[info["n_fit"]]]),
        "test_start": str(test_times[0]), "test_end": str(test_times[-1]),
        "large_change_count": int(jump.sum()),
        "mae_change_ge_5": float(errors[jump].mean()),
        "mae_change_lt_5": float(errors[~jump].mean()),
    }
    with (OUTPUT_DIR / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["time", "true_co2", *[f"pred_{k}" for k in predictions]])
        for time, target, *preds in zip(test_times, actual, *predictions.values()):
            writer.writerow([time.strftime("%Y-%m-%d %H:%M"), target, *[f"{v:.8f}" for v in preds]])
    report = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    (OUTPUT_DIR / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

"""任务三：用过去 2 小时的气象指标预测下一时刻 CO2。

运行（在「任务三」目录下）：

    pip install -r requirements.txt
    python forecast_co2.py

结果写到 outputs/。
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "weather.csv"
OUTPUT_DIR = ROOT / "outputs"
WINDOW = 12  # 10 分钟一次，12 个点就是过去 2 小时
TRAIN_RATIO = 0.8
RANDOM_STATE = 0
MISSING = -9999.0


def load_weather(path: Path) -> tuple[list[str], np.ndarray, list[datetime]]:
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        header = next(reader)
        rows = list(reader)
    times = [datetime.strptime(row[0], "%Y/%m/%d %H:%M") for row in rows]
    values = np.array([[float(cell) for cell in row[1:]] for row in rows], dtype=np.float64)
    values[values == MISSING] = np.nan
    return header[1:], values, times


def interpolate_columns(values: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    filled = values.copy()
    missing_counts = {}
    index = np.arange(len(filled))
    for col in range(filled.shape[1]):
        series = filled[:, col]
        missing = np.isnan(series)
        missing_counts[str(col)] = int(missing.sum())
        if not missing.any():
            continue
        valid = ~missing
        if valid.sum() == 0:
            raise RuntimeError(f"第 {col} 列全部缺失")
        series[missing] = np.interp(index[missing], index[valid], series[valid])
        filled[:, col] = series
    return filled, missing_counts


def make_windows(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = []
    targets = []
    target_index = []
    for end in range(window, len(values)):
        features.append(values[end - window : end].reshape(-1))
        targets.append(values[end, -1])
        target_index.append(end)
    return np.vstack(features), np.array(targets), np.array(target_index)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-6, None))) * 100)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape": mape,
        "r2": float(r2_score(y_true, y_pred)),
    }


def save_series_plot(times, y_true, predictions: dict[str, np.ndarray], path: Path, max_points: int = 800) -> None:
    sl = slice(-max_points, None)
    plt.figure(figsize=(9, 4.2))
    plt.plot(times[sl], y_true[sl], label="true", linewidth=1.4)
    for name, pred in predictions.items():
        plt.plot(times[sl], pred[sl], label=name, linewidth=1.0, alpha=0.85)
    plt.xlabel("Time")
    plt.ylabel("CO2 (ppm)")
    plt.title("Test-set CO2 forecast (last segment)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_scatter(y_true: np.ndarray, y_pred: np.ndarray, path: Path, title: str) -> None:
    plt.figure(figsize=(4.8, 4.6))
    plt.scatter(y_true, y_pred, s=8, alpha=0.35)
    low = min(y_true.min(), y_pred.min())
    high = max(y_true.max(), y_pred.max())
    plt.plot([low, high], [low, high], color="black", linestyle="--")
    plt.xlabel("True CO2 (ppm)")
    plt.ylabel("Predicted CO2 (ppm)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_residual(y_true: np.ndarray, y_pred: np.ndarray, path: Path, title: str) -> None:
    residual = y_pred - y_true
    plt.figure(figsize=(5.2, 4.0))
    plt.hist(residual, bins=40)
    plt.xlabel("Prediction error (ppm)")
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_metric_bars(results: list[dict], path: Path) -> None:
    names = [row["model"] for row in results]
    maes = [row["mae"] for row in results]
    rmses = [row["rmse"] for row in results]
    x = np.arange(len(names))
    width = 0.36
    plt.figure(figsize=(6.4, 4.2))
    plt.bar(x - width / 2, maes, width, label="MAE")
    plt.bar(x + width / 2, rmses, width, label="RMSE")
    plt.xticks(x, names, rotation=15)
    plt.ylabel("ppm")
    plt.title("Test error by model")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    columns, raw, times = load_weather(DATA_PATH)
    filled, missing_by_col = interpolate_columns(raw)
    missing_named = {columns[int(idx)]: count for idx, count in missing_by_col.items() if count}

    features, targets, target_index = make_windows(filled, WINDOW)
    split = int(len(features) * TRAIN_RATIO)
    x_train, x_test = features[:split], features[split:]
    y_train, y_test = targets[:split], targets[split:]
    test_times = [times[i] for i in target_index[split:]]

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # 持续法：直接把窗口最后一个时刻的 CO2 当作下一时刻预测。
    last_co2_train = x_train[:, -1]
    last_co2_test = x_test[:, -1]

    models = {
        "persistence": None,
        "ridge": Ridge(alpha=1.0),
        "hist_gbrt": HistGradientBoostingRegressor(
            max_depth=6,
            learning_rate=0.08,
            max_iter=250,
            random_state=RANDOM_STATE,
        ),
        "mlp": MLPRegressor(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=200,
            random_state=RANDOM_STATE,
            early_stopping=True,
        ),
    }

    predictions = {}
    results = []
    y_train_delta = y_train - last_co2_train
    for name, model in models.items():
        if name == "persistence":
            pred = last_co2_test
        elif name == "mlp":
            # MLP 直接拟合绝对浓度不稳定，改为预测相对上一时刻的增量。
            model.fit(x_train_scaled, y_train_delta)
            pred = last_co2_test + model.predict(x_test_scaled)
        else:
            model.fit(x_train_scaled, y_train)
            pred = model.predict(x_test_scaled)
        predictions[name] = pred
        row = {"model": name, **metrics(y_test, pred)}
        results.append(row)
        print(f"{name}: MAE={row['mae']:.3f} RMSE={row['rmse']:.3f} MAPE={row['mape']:.3f}% R2={row['r2']:.4f}")

    best = min((row for row in results if row["model"] != "persistence"), key=lambda row: row["rmse"])
    save_series_plot(test_times, y_test, {best["model"]: predictions[best["model"]], "persistence": predictions["persistence"]}, OUTPUT_DIR / "forecast_curve.png")
    save_scatter(y_test, predictions[best["model"]], OUTPUT_DIR / "scatter_best.png", f"{best['model']} prediction vs true")
    save_residual(y_test, predictions[best["model"]], OUTPUT_DIR / "residual_best.png", f"{best['model']} residual")
    save_metric_bars(results, OUTPUT_DIR / "metric_bars.png")

    with (OUTPUT_DIR / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["time", "true_co2", *[f"pred_{name}" for name in predictions]])
        for i, time in enumerate(test_times):
            writer.writerow(
                [time.strftime("%Y-%m-%d %H:%M"), f"{y_test[i]:.4f}", *[f"{predictions[name][i]:.4f}" for name in predictions]]
            )

    payload = {
        "n_rows": int(len(filled)),
        "n_features": int(filled.shape[1]),
        "window": WINDOW,
        "n_windows": int(len(features)),
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "train_ratio": TRAIN_RATIO,
        "split": "chronological, first 80% windows train, last 20% test",
        "time_start": times[0].isoformat(sep=" "),
        "time_end": times[-1].isoformat(sep=" "),
        "missing_filled": missing_named,
        "co2_train_mean": float(y_train.mean()),
        "co2_test_mean": float(y_test.mean()),
        "results": results,
        "best_model": best["model"],
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已写入 {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

"""运行 python -m unittest discover -s 任务三。"""

import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

import numpy as np

import forecast_co2 as model


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.times = [datetime(2020, 1, 1) + i * model.STEP for i in range(30)]
        self.data = np.arange(30 * 21, dtype=float).reshape(30, 21)

    def test_exact_history_and_observed_target(self):
        x, y, idx, _ = model.make_windows(self.data, self.times)
        self.assertEqual(x.shape, (18, 252))
        np.testing.assert_array_equal(x[0], self.data[:12].ravel())
        np.testing.assert_array_equal(y, self.data[12:, -1])
        np.testing.assert_array_equal(idx, np.arange(12, 30))

    def test_no_interpolation_or_missing_targets(self):
        self.data[12, -1] = np.nan
        _, _, idx, _ = model.make_windows(self.data, self.times)
        np.testing.assert_array_equal(idx, np.arange(25, 30))
        self.data[12, -1] = 422
        self.data[12, 0] = np.nan  # 预测时不需要目标时刻的其他气象量。
        _, _, idx, _ = model.make_windows(self.data, self.times)
        self.assertEqual(idx[0], 12)
        self.assertEqual(idx[1], 25)

    def test_time_gap_including_target(self):
        times = self.times[:12] + [t + timedelta(minutes=90) for t in self.times[12:]]
        _, _, idx, stats = model.make_windows(self.data, times)
        self.assertEqual(stats["windows_crossing_gap"], 12)
        np.testing.assert_array_equal(idx, np.arange(24, 30))

    def test_duplicate_and_inconsistent_timestamps(self):
        times = [self.times[0], *self.times]
        data = np.vstack([self.data[0], self.data])
        _, _, idx, stats = model.make_windows(data, times)
        self.assertEqual(stats["duplicate_rows"], 1)
        self.assertEqual(idx[0], 13)
        data[0, 0] += 1
        with self.assertRaises(ValueError):
            model.make_windows(data, times)
        with self.assertRaises(ValueError):
            model.make_windows(self.data, self.times[::-1])

    def test_selection_ignores_test_targets(self):
        x = np.zeros((100, 252))
        y = np.ones(100)
        y[80:] = 2  # 测试集最优与验证集最优不同。
        def dummy(train, labels, query):
            self.assertIn(len(labels), (64, 80))
            self.assertTrue(np.all(labels == 1))
            return {k: np.full(len(query), i + 1) for i, k in enumerate(model.CANDIDATES)}

        with patch.object(model, "forecast", side_effect=dummy):
            _, info = model.experiment(x, y)
        self.assertEqual(info["best_model"], model.CANDIDATES[0])
        self.assertEqual(info["results"][1]["rmse"], 0)


if __name__ == "__main__":
    unittest.main()

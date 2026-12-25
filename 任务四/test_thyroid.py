"""运行 python -m unittest discover -s 任务四。"""

import unittest

import numpy as np

import detect_thyroid as model


class DetectorTests(unittest.TestCase):
    def test_calibration_rank_and_ties(self):
        scores = np.arange(1, 461, dtype=float)[::-1]
        threshold = model.calibration_threshold(scores, 0.05)
        self.assertEqual(threshold, 438)
        self.assertEqual(model.calibration_threshold(scores, 0.01), 457)
        row = model.evaluate(np.array([0, 0, 1, 1]), np.array([5, 438, 438, 439]), threshold)
        self.assertEqual([row["tn"], row["fp"], row["fn"], row["tp"]], [2, 0, 1, 1])
        with self.assertRaises(ValueError):
            model.calibration_threshold(np.ones(5), 0.01)

    def test_future_samples_do_not_affect_calibration_or_other_predictions(self):
        rng = np.random.default_rng(23)
        train = rng.normal(size=(520, 6))
        test = rng.normal(size=(20, 6))
        bank, strict, fit, _ = model.fit_and_score(train, test)
        self.assertEqual(len(fit), 390)
        np.testing.assert_allclose(fit.mean(axis=0), 0, atol=1e-12)
        test[-1] += 1e4
        other, second, _, _ = model.fit_and_score(train, test)
        self.assertEqual(strict, second)
        for name, (scores, cutoff) in bank.items():
            self.assertEqual(cutoff, other[name][1])
            np.testing.assert_allclose(scores[:-1], other[name][0][:-1])

    def test_original_split_and_label_contract(self):
        train, labels, names = model.load_csv(model.TRAIN_PATH, False)
        test, y, test_names = model.load_csv(model.TEST_PATH, True)
        self.assertIsNone(labels)
        self.assertEqual(names, test_names)
        self.assertEqual(train.shape, (1839, 6))
        self.assertEqual(test.shape, (1933, 6))
        self.assertEqual(y.sum(), 94)


if __name__ == "__main__":
    unittest.main()

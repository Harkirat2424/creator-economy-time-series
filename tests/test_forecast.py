"""Quick baseline and data-integrity checks; no statsmodels needed."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forecast import baseline_forecasts, load_weekly, measure, split_holdout


class CreatorTimeSeriesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weekly = load_weekly(ROOT / "data" / "combine.csv")
        cls.train, cls.test = split_holdout(cls.weekly)

    def test_dataset_integrity(self):
        self.assertEqual(len(self.weekly), 262)
        self.assertEqual(str(self.weekly.index[0].date()), "2020-12-27")
        self.assertEqual(str(self.weekly.index[-1].date()), "2025-12-28")
        self.assertEqual(len(self.train), 236)
        self.assertEqual(len(self.test), 26)
        self.assertEqual(str(self.test.index[0].date()), "2025-07-06")

    def test_report_descriptives(self):
        for platform, expected_mean in (
            ("Patreon", 83.27), ("Substack", 16.96), ("Kajabi", 4.75)
        ):
            self.assertAlmostEqual(float(self.weekly[platform].mean()), expected_mean, places=2)

    def test_report_baseline_maes(self):
        forecasts = baseline_forecasts(self.train, 26)
        expected = {
            "Patreon": (5.15, 8.31), "Substack": (14.42, 30.65), "Kajabi": (0.92, 1.50)
        }
        for platform, (naive_mae, seasonal_mae) in expected.items():
            actual = self.test[platform]
            self.assertAlmostEqual(
                measure(actual, forecasts["Naive"][platform])["mae"], naive_mae, places=2
            )
            self.assertAlmostEqual(
                measure(actual, forecasts["Seasonal naive"][platform])["mae"],
                seasonal_mae, places=2,
            )


if __name__ == "__main__":
    unittest.main()

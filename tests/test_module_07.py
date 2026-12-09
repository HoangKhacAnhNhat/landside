import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from modules.module_07_virtual_pwp.module import predict_pore_pressure


class TestModule07(unittest.TestCase):
    def test_predict_non_negative(self):
        model = LinearRegression().fit(
            pd.DataFrame({"feature_soil_moisture_percent": [10.0, 20.0]}),
            np.array([-1.0, 1.0]),
        )
        self.assertGreaterEqual(predict_pore_pressure(model, 10.0), 0.0)

    def test_predict_rejects_non_finite_input(self):
        model = LinearRegression().fit(
            pd.DataFrame({"feature_soil_moisture_percent": [10.0, 20.0]}),
            np.array([0.0, 1.0]),
        )
        with self.assertRaises(ValueError):
            predict_pore_pressure(model, float("nan"))

    def test_training_dataset_exists_and_has_expected_splits(self):
        path = Path("outputs/module_06/dataset_A_virtual_pwp/dataset_A_virtual_pwp.csv")
        self.assertTrue(path.exists())
        df = pd.read_csv(path)
        self.assertEqual(set(df["split"].unique()), {"train", "validation", "test"})
        self.assertTrue((df["target_pore_pressure_kpa"] >= 0).all())


if __name__ == "__main__":
    unittest.main()

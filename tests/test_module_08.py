import unittest
import pandas as pd

from modules.module_08_landslide_prediction.module import (
    _feature_columns, _metrics, CLASS_ORDER, MOISTURE_COL, PREDICTED_PWP_COL,
)


class TestModule08(unittest.TestCase):
    def test_feature_selection_excludes_label_and_simulated_pwp(self):
        df = pd.DataFrame(columns=[
            MOISTURE_COL, PREDICTED_PWP_COL, "feature_pore_pressure_kpa",
            "acc_x_rms", "gyro_magnitude_peak", "landslide_state",
            "synthetic_state", "time_min", "mpu_phase",
        ])
        cols = _feature_columns(df)
        self.assertIn(MOISTURE_COL, cols)
        self.assertIn(PREDICTED_PWP_COL, cols)
        self.assertIn("acc_x_rms", cols)
        self.assertIn("gyro_magnitude_peak", cols)
        self.assertNotIn("feature_pore_pressure_kpa", cols)
        self.assertNotIn("landslide_state", cols)
        self.assertNotIn("synthetic_state", cols)
        self.assertNotIn("time_min", cols)

    def test_metrics_are_finite(self):
        result = _metrics(["Normal", "Sliding", "Normal"], ["Normal", "Sliding", "Sliding"])
        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertGreaterEqual(result["macro_f1"], 0)
        self.assertLessEqual(result["macro_f1"], 1)

    def test_class_order_has_four_states(self):
        self.assertEqual(len(CLASS_ORDER), 4)
        self.assertEqual(len(set(CLASS_ORDER)), 4)


if __name__ == "__main__":
    unittest.main()

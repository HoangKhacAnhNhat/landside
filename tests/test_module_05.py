import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.module_05_mpu6050_processing.signal_filter import lowpass_filter
from modules.module_05_mpu6050_processing.feature_extractor import process_mpu6050_dataframe


class TestModule5(unittest.TestCase):
    def test_lowpass_reduces_high_frequency_component(self):
        fs = 50
        t = np.arange(0, 10, 1/fs)
        x = np.sin(2*np.pi*2*t) + 0.5*np.sin(2*np.pi*18*t)
        y = lowpass_filter(x, fs, cutoff_hz=10, order=4)
        # Compare interior RMS error against the retained 2-Hz component.
        target = np.sin(2*np.pi*2*t)
        err_before = np.sqrt(np.mean((x[100:-100] - target[100:-100])**2))
        err_after = np.sqrt(np.mean((y[100:-100] - target[100:-100])**2))
        self.assertLess(err_after, err_before * 0.25)

    def test_feature_windows_and_columns(self):
        fs = 50
        t = np.arange(0, 5, 1/fs)
        df = pd.DataFrame({
            "scenario_id": "S",
            "time_s": t,
            "time_min": t/60,
            "phase": "rain",
            "synthetic_state": "normal",
            "acc_x_m_s2": 0.1*np.sin(2*np.pi*2*t),
            "acc_y_m_s2": 0.1*np.sin(2*np.pi*3*t),
            "acc_z_m_s2": 9.80665 + 0.1*np.sin(2*np.pi*4*t),
            "gyro_x_deg_s": 0.2*np.sin(2*np.pi*2*t),
            "gyro_y_deg_s": 0.2*np.sin(2*np.pi*3*t),
            "gyro_z_deg_s": 0.2*np.sin(2*np.pi*4*t),
        })
        features = process_mpu6050_dataframe(df, "S")
        self.assertEqual(len(features), 5)
        self.assertIn("acc_dynamic_magnitude_rms", features.columns)
        self.assertIn("gyro_magnitude_rms", features.columns)
        self.assertIn("acc_x_rms", features.columns)

    def test_invalid_cutoff_raises(self):
        with self.assertRaises(ValueError):
            lowpass_filter(np.arange(100, dtype=float), 50, cutoff_hz=30, order=4)


if __name__ == "__main__":
    unittest.main()

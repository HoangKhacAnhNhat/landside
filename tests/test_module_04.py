import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.module_04_mpu6050_simulation.signal_model import simulate_mpu6050_signal


class TestModule4(unittest.TestCase):
    def setUp(self):
        self.scenario = {
            "scenario_id": "TEST_R90_T10",
            "rainfall_duration_min": 10,
        }

    def test_signal_has_six_axes_and_state_labels(self):
        df = simulate_mpu6050_signal(self.scenario)
        required = {
            "acc_x_m_s2", "acc_y_m_s2", "acc_z_m_s2",
            "gyro_x_deg_s", "gyro_y_deg_s", "gyro_z_deg_s",
            "synthetic_state", "time_s"
        }
        self.assertTrue(required.issubset(df.columns))
        self.assertEqual(
            set(df["synthetic_state"].unique()),
            {"normal", "disturbance", "pre_sliding", "sliding"}
        )

    def test_sample_count_matches_rate_and_duration(self):
        df = simulate_mpu6050_signal(self.scenario)
        # 10 min rain + 60 min post-rain, 50 Hz, including t=0.
        self.assertEqual(len(df), 70 * 60 * 50 + 1)

    def test_accelerometer_includes_gravity_scale(self):
        df = simulate_mpu6050_signal(self.scenario)
        # With small tilt, average acceleration magnitude should be near g.
        mag = (
            df["acc_x_m_s2"]**2 +
            df["acc_y_m_s2"]**2 +
            df["acc_z_m_s2"]**2
        )**0.5
        self.assertGreater(float(mag.mean()), 9.0)
        self.assertLess(float(mag.mean()), 10.7)


if __name__ == "__main__":
    unittest.main()

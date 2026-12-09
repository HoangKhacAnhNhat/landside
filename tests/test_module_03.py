import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.module_03_pore_pressure.pore_pressure_model import simulate_pore_pressure


class TestModule3(unittest.TestCase):
    def test_pressure_is_nonnegative_and_bounded(self):
        import pandas as pd
        sample = pd.DataFrame([
            {"scenario_id":"T", "time_min":0, "phase":"initial",
             "rainfall_rate_mm_h":0, "rainfall_cumulative_mm":0,
             "soil_moisture_percent":15.0},
            {"scenario_id":"T", "time_min":1, "phase":"rain",
             "rainfall_rate_mm_h":90, "rainfall_cumulative_mm":1.5,
             "soil_moisture_percent":20.0},
            {"scenario_id":"T", "time_min":2, "phase":"rain",
             "rainfall_rate_mm_h":0, "rainfall_cumulative_mm":3.0,
             "soil_moisture_percent":25.0},
        ])
        result = simulate_pore_pressure(sample)
        self.assertTrue((result["pore_pressure_kpa"] >= 0).all())
        self.assertTrue((result["pore_pressure_kpa"] <= 8.0).all())

    def test_pressure_columns_exist(self):
        import pandas as pd
        sample = pd.DataFrame([
            {"scenario_id":"T", "time_min":0, "phase":"initial",
             "rainfall_rate_mm_h":0, "rainfall_cumulative_mm":0,
             "soil_moisture_percent":15.0},
            {"scenario_id":"T", "time_min":1, "phase":"post_rain",
             "rainfall_rate_mm_h":0, "rainfall_cumulative_mm":1.5,
             "soil_moisture_percent":20.0},
        ])
        result = simulate_pore_pressure(sample)
        self.assertIn("pore_pressure_kpa", result.columns)
        self.assertIn("delayed_moisture_percent", result.columns)


if __name__ == "__main__":
    unittest.main()

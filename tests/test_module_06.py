import sys
from pathlib import Path
import unittest
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.module_06_dataset.builder import (
    build_virtual_pwp_dataset, build_landslide_dataset, MPU_FEATURE_COLUMNS
)


class TestModule6(unittest.TestCase):
    def setUp(self):
        self.pwp = pd.DataFrame({
            "scenario_id": ["A"]*3 + ["B"]*3 + ["C"]*3,
            "time_min": [0,1,2]*3,
            "phase": ["rain"]*9,
            "soil_moisture_percent": [15,16,17]*3,
            "pore_pressure_kpa": [0,.1,.2]*3,
        })
        rows=[]
        for scenario in ["A","B","C"]:
            for i,t in enumerate([0.01,1.01,2.01]):
                row={"scenario_id":scenario,"time_min":t,
                     "synthetic_state":["normal","pre_sliding","sliding"][i],
                     "window_index":i,"window_start_s":i,"window_end_s":i+1,
                     "time_s":i+.5,"sample_count":50,"phase":"rain"}
                row.update({c:0.1 for c in MPU_FEATURE_COLUMNS})
                rows.append(row)
        self.mpu=pd.DataFrame(rows)

    def test_dataset_a_has_moisture_input_and_pwp_target(self):
        from config import settings
        settings.DATASET_SPLIT["scenario_to_split"] = {
            "A":"train","B":"validation","C":"test"
        }
        d=build_virtual_pwp_dataset(self.pwp)
        self.assertIn("feature_soil_moisture_percent",d.columns)
        self.assertIn("target_pore_pressure_kpa",d.columns)
        self.assertEqual(len(d),9)

    def test_dataset_b_has_independent_target_and_features(self):
        from config import settings
        settings.DATASET_SPLIT["scenario_to_split"] = {
            "A":"train","B":"validation","C":"test"
        }
        d=build_landslide_dataset(self.pwp,self.mpu)
        self.assertIn("feature_pore_pressure_kpa",d.columns)
        self.assertIn("acc_dynamic_magnitude_rms",d.columns)
        self.assertIn("landslide_state",d.columns)
        self.assertEqual(len(d),9)
        self.assertEqual(set(d["landslide_state"]),{"Normal","Pre-sliding","Sliding"})

    def test_splits_are_scenario_grouped(self):
        from config import settings
        settings.DATASET_SPLIT["scenario_to_split"] = {
            "A":"train","B":"validation","C":"test"
        }
        d=build_virtual_pwp_dataset(self.pwp)
        self.assertEqual(d.groupby("scenario_id")["split"].nunique().max(),1)


if __name__ == "__main__":
    unittest.main()

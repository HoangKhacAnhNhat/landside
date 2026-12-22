"""G2 (i): chạy lại pipeline gốc 9be6b87 trong thư mục tạm, so với kết quả đã commit,
và đo hai lối tắt (luật thời gian, ngưỡng 1 đặc trưng) trên Dataset B gốc."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from v2 import evaluate as E

ORIG = "9be6b87"
FILES = ["outputs/module_07/virtual_pwp/best_model_metrics.csv",
         "outputs/module_08/landslide_prediction/best_model_metrics.csv"]


def main():
    res = {"commit": ORIG}
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(f"git archive {ORIG} | tar -x -C {tmp}", shell=True, check=True)
        subprocess.run([sys.executable, "main.py"], cwd=tmp, check=True, capture_output=True)
        for f in FILES:
            new = pd.read_csv(Path(tmp) / f)
            old = pd.read_csv(f)
            num = old.select_dtypes("number").columns
            res[f] = {"max_abs_diff": float(np.abs(new[num].to_numpy() - old[num].to_numpy()).max()),
                      "rerun": new.to_dict("records")}
        B = pd.read_csv(Path(tmp) / "outputs/module_06/dataset_B_landslide/dataset_B_landslide.csv")
    code = B["landslide_state_code"]
    tr, te = B[B.split == "train"], B[B.split == "test"]
    T = te.groupby("scenario_id")["time_min"].transform("max")
    r = te["time_min"] / T
    res["time_rule_test_macro_f1"] = E.macro_f1(te["landslide_state_code"], np.select([r < .2, r < .5, r < .85], [0, 1, 2], 3))
    cols = [c for c in B.columns if c.startswith(("acc_", "gyro_"))]
    best = max((E.macro_f1(te["landslide_state_code"],
                           DecisionTreeClassifier(max_leaf_nodes=4, random_state=0).fit(tr[[c]], tr["landslide_state_code"]).predict(te[[c]])), c)
               for c in cols)
    res["single_feature_test_macro_f1"], res["single_feature"] = best
    rf = res[FILES[1]]["rerun"]
    res["G2_original_reproduced"] = all(v["max_abs_diff"] < 1e-9 for k, v in res.items() if k in FILES)
    Path("v2/outputs/v2_g2_original.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print({k: v for k, v in res.items() if k not in FILES}, [res[f]["max_abs_diff"] for f in FILES])


if __name__ == "__main__":
    main()

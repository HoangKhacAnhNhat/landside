"""G3 (bổ sung, D10): nhãn nhất quán với vật lý.
Mọi đoạn Sliding phải bắt đầu đúng lúc FS < 1 lần đầu, PWP tại đó cao hơn lúc mưa bắt đầu,
và không có chuyển vị khi FS >= 1.20 trước phá hoại."""
import json
from pathlib import Path

import pandas as pd

r = pd.read_parquet("v2/outputs/v2_rows.parquet")
checked, bad, pwp = 0, [], []
for sid, g in r.groupby("scenario_id"):
    g = g.reset_index(drop=True)
    sl = g[g["h_state_phys"] == 3]
    if sl.empty:
        continue
    checked += 1
    tf = int(g["h_t_fail"].iloc[0])
    rs = int(g.loc[g["h_rain_mm"] > 0, "minute"].min())
    ok = sl["minute"].min() == tf and g["h_fs_true"].iloc[tf] < 1 and g["h_pwp_true"].iloc[tf] > g["h_pwp_true"].iloc[rs]
    pwp.append(float(g["h_pwp_true"].iloc[tf]))
    if not ok:
        bad.append(sid)
pre = r[(r["h_t_fail"] < 0) | (r["minute"] < r["h_t_fail"])]
res = {"scenarios_with_sliding": checked, "inconsistent": bad,
       "pwp_at_failure_kpa_min": min(pwp), "pwp_at_failure_kpa_median": float(pd.Series(pwp).median()),
       "max_velocity_when_fs_ge_1_20_before_failure": float(pre.loc[pre["h_fs_true"] >= 1.20, "h_v_true"].max())}
res["G3"] = "PASS" if not bad and res["max_velocity_when_fs_ge_1_20_before_failure"] == 0 else "FAIL"
Path("v2/outputs/v2_g3_consistency.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")
print(res)

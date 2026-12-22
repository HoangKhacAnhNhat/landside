"""Sinh toàn bộ kịch bản v2 và bảng hàng-phút (v2/PLAN.md mục 4)."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from v2 import config_v2 as C
from v2 import generator as G
from v2 import features as F


def all_params():
    rng = np.random.default_rng(C.SCENARIO_SEED)
    params = []
    splits = ["train"] * C.N_TRAIN + ["val"] * C.N_VAL + ["test"] * C.N_TEST
    for i, split in enumerate(splits):
        p = G.draw_params(rng, f"S{i:04d}")
        p["split"] = split
        params.append(p)
    for j in range(C.N_OOD):
        p = G.draw_params(rng, f"O{j:04d}", ood=True)
        p["split"] = "ood"
        params.append(p)
    return params


def build_one(p):
    h = G.hydro(p)
    rain_obs, theta_obs = G.observe(p, h)
    raw = G.mpu_raw(p, h)
    f = F.minute_features(raw, rain_obs, theta_obs)
    hidden = h.drop(columns=["scenario_id", "minute"]).add_prefix("h_")
    out = pd.concat([h[["scenario_id", "minute"]], hidden, f], axis=1)
    out["split"] = p["split"]
    return out


def build(workers=4):
    params = all_params()
    with ProcessPoolExecutor(workers) as ex:
        frames = list(ex.map(build_one, params, chunksize=4))
    rows = pd.concat(frames, ignore_index=True)
    pdf = pd.DataFrame(params)
    tf = rows.groupby("scenario_id")["h_t_fail"].first()
    pdf["t_fail"] = pdf["scenario_id"].map(tf)
    pdf["failed"] = pdf["t_fail"] >= 0
    return pdf, rows

"""Chạy v2 theo đúng thứ tự của v2/PLAN.md.

    python -m v2.run_v2 gen      # sinh dữ liệu
    python -m v2.run_v2 g0       # cổng bộ sinh (chỉ train+val, không AI)
    python -m v2.run_v2 g1       # chống rò rỉ
    python -m v2.run_v2 models   # G2 đối chứng nhãn đồng hồ v2, T2, T1, OOD, kết luận
Chạy từ thư mục gốc repo.
"""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from v2 import config_v2 as C
from v2 import dataset as D
from v2 import evaluate as E
from v2 import features as F

OUT = Path("v2/outputs")
ROWS = OUT / "v2_rows.parquet"


def _dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8", newline="\n")


def _csv(name, df):
    df.to_csv(OUT / name, index=False, lineterminator="\n")


def stage_gen():
    OUT.mkdir(parents=True, exist_ok=True)
    pdf, rows = D.build()
    rows.to_parquet(ROWS, index=False)
    _csv("v2_scenarios.csv", pdf)
    _dump("v2_environment.json", {"python": sys.version, "platform": platform.platform(),
                                   "numpy": np.__version__, "pandas": pd.__version__,
                                   "sklearn": sklearn.__version__, "rows": int(len(rows)),
                                   "scenarios": int(len(pdf))})
    print(pdf.groupby("split")["failed"].agg(["size", "mean"]))


def load():
    rows = pd.read_parquet(ROWS)
    return rows, F.feature_columns(rows)


def stage_g0():
    rows, cols = load()
    tv = rows[rows["split"].isin(["train", "val"])]
    scen = pd.read_csv(OUT / "v2_scenarios.csv")
    fail_frac = float(scen.loc[scen["split"].isin(["train", "val"]), "failed"].mean())
    single = E.best_single_feature(rows[rows["split"] == "train"], rows[rows["split"] == "val"], cols, "h_state_phys")
    clock_f1 = E.macro_f1(tv["h_state_phys"], E.clock_rule(tv))
    res = {
        "a_fail_fraction": fail_frac, "a_pass": 0.30 <= fail_frac <= 0.70,
        "b_best_single_feature": single.iloc[0]["feature"], "b_macro_f1_val": float(single.iloc[0]["macro_f1"]),
        "b_pass": float(single.iloc[0]["macro_f1"]) <= 0.90,
        "c_clock_rule_macro_f1": clock_f1, "c_pass": clock_f1 <= 0.70,
        "state_counts_train_val": tv["h_state_phys"].value_counts().sort_index().to_dict(),
    }
    res["G0"] = "PASS" if (res["a_pass"] and res["b_pass"] and res["c_pass"]) else "FAIL"
    _dump("v2_g0_gate.json", res)
    _csv("v2_g0_single_feature.csv", single)
    print(json.dumps(res, indent=2, default=float))


def stage_g1():
    from v2 import generator as G
    rows, cols = load()
    hidden_like = [c for c in cols if c.startswith("h_") or c in ("scenario_id", "minute", "split")]
    ids = rows.groupby("split")["scenario_id"].unique()
    disjoint = all(len(set(ids[a]) & set(ids[b])) == 0 for a in ids.index for b in ids.index if a < b)
    # đổi dữ liệu sau phút t0 -> đặc trưng các phút < t0 phải giữ nguyên
    p = D.all_params()[0]
    h = G.hydro(p)
    ro, to = G.observe(p, h)
    raw = G.mpu_raw(p, h)
    t0 = len(h) // 2
    f1 = F.minute_features(raw, ro, to)
    raw2, ro2, to2 = raw.copy(), ro.copy(), to.copy()
    rng = np.random.default_rng(0)
    raw2[:, t0 * 60 * C.MPU_FS_HZ:] += rng.normal(0, 5, raw2[:, t0 * 60 * C.MPU_FS_HZ:].shape)
    ro2[t0:] += 50.0
    to2[t0:] += 10.0
    f2 = F.minute_features(raw2, ro2, to2)
    same = bool(np.allclose(f1.iloc[:t0].to_numpy(), f2.iloc[:t0].to_numpy(), equal_nan=True))
    changed = bool(not np.allclose(f1.iloc[t0:].to_numpy(), f2.iloc[t0:].to_numpy(), equal_nan=True))
    res = {"no_hidden_columns_in_X": len(hidden_like) == 0, "splits_disjoint": disjoint,
           "past_features_unchanged_by_future": same, "future_features_do_change": changed,
           "n_features": len(cols), "features": cols}
    res["G1"] = "PASS" if (res["no_hidden_columns_in_X"] and disjoint and same and changed) else "FAIL"
    _dump("v2_g1_gate.json", res)
    print({k: v for k, v in res.items() if k != "features"})


def _fit_avg(make, X, y, Xs):
    preds = [np.zeros(len(x)) if x is not None else None for x in Xs]
    probs = [[] for _ in Xs]
    for seed in C.MODEL_SEEDS:
        m = make(seed).fit(X, y)
        for k, x in enumerate(Xs):
            probs[k].append(m.predict_proba(x))
    return [np.mean(p, axis=0) for p in probs]


def hgb(seed):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=seed)


def rf(seed):
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1,
                                  class_weight="balanced_subsample", random_state=seed)


COMBO = ["rain_cum", "rain_30min", "theta_obs", "tilt_rate_5min"]
RULES = {"B-rain": "rain_30min", "B-theta": "theta_obs", "B-tilt": "tilt_rate_5min", "B-time": "time_since_rain_start"}


def stage_models():
    g0 = json.loads((OUT / "v2_g0_gate.json").read_text())
    g1 = json.loads((OUT / "v2_g1_gate.json").read_text())
    if g0["G0"] != "PASS" or g1["G1"] != "PASS":
        raise SystemExit("G0/G1 chưa PASS: không chạy mô hình (PLAN mục 7).")
    rows, cols = load()
    split = {s: rows[rows["split"] == s] for s in ("train", "val", "test", "ood")}

    # ---- G2 (ii): nhãn đồng hồ trên dữ liệu v2 ----
    tr, te = split["train"], split["test"]
    no_time = [c for c in cols if c not in F.TIME_COLS]
    p_all, = _fit_avg(hgb, tr[cols], tr["h_state_clock"], [te[cols]])
    p_nt, = _fit_avg(hgb, tr[no_time], tr["h_state_clock"], [te[no_time]])
    g2 = {"hgb_clock_label_test_macro_f1": E.macro_f1(te["h_state_clock"], p_all.argmax(1)),
          "hgb_clock_label_no_time_test_macro_f1": E.macro_f1(te["h_state_clock"], p_nt.argmax(1)),
          "clock_rule_on_clock_label_test": E.macro_f1(te["h_state_clock"], E.clock_rule(te))}

    # ---- T1 (mô tả) ----
    p_t1, = _fit_avg(hgb, tr[cols], tr["h_state_phys"], [te[cols]])
    single_t1 = E.best_single_feature(tr, te, cols, "h_state_phys").iloc[0]
    t1 = pd.DataFrame([
        {"method": "HGB", "test_macro_f1": E.macro_f1(te["h_state_phys"], p_t1.argmax(1))},
        {"method": f"single_feature:{single_t1['feature']}", "test_macro_f1": float(single_t1["macro_f1"])},
        {"method": "clock_rule", "test_macro_f1": E.macro_f1(te["h_state_phys"], E.clock_rule(te))},
    ])

    # ---- T2 (chính) ----
    R = {s: E.t2_rows(split[s]) for s in split}
    scores = {s: {} for s in R}
    for name, col in RULES.items():
        for s in R:
            scores[s][name] = R[s][col].to_numpy()
    # B-vib: chọn đặc trưng MPU tốt nhất trên train
    vib = []
    for col in [c for c in cols if c.startswith("mpu_")]:
        ch = E.choose_threshold(R["train"], R["train"][col].to_numpy())
        vib.append((ch["d3"], col))
    vib_col = max(vib)[1]
    for s in R:
        scores[s]["B-vib"] = R[s][vib_col].to_numpy()
    combo = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    combo.fit(R["train"][COMBO], R["train"]["y_t2"])
    for s in R:
        scores[s]["B-combo"] = combo.predict_proba(R[s][COMBO])[:, 1]
    no_mpu = [c for c in cols if not c.startswith(("mpu_", "tilt_"))]
    for name, make, fc in (("HGB", hgb, cols), ("RF", rf, cols), ("HGB-noMPU", hgb, no_mpu), ("HGB-noTime", hgb, no_time)):
        ps = _fit_avg(make, R["train"][fc], R["train"]["y_t2"], [R[s][fc] for s in R])
        for s, pr in zip(R, ps):
            scores[s][name] = pr[:, 1]

    table = []
    thr = {}
    for name in scores["val"]:
        ch = E.choose_threshold(R["val"], scores["val"][name])
        thr[name] = ch["threshold"]
        row = {"method": name, "threshold": ch["threshold"], "val_d3": ch["d3"], "val_fa": ch["fa"]}
        for s in ("test", "ood"):
            ev = E.evaluate(R[s], scores[s][name], ch["threshold"])
            row.update({f"{s}_{k}": v for k, v in ev.items()})
        table.append(row)
    table = pd.DataFrame(table)
    baselines = table[table["method"].str.startswith("B-")].sort_values(["val_d3", "val_fa"], ascending=[False, True])
    primary = baselines.iloc[0]["method"]
    deltas = E.bootstrap_delta(R["test"], scores["test"]["HGB"], scores["test"][primary], thr["HGB"], thr[primary])
    t_h = table.set_index("method")
    delta = float(t_h.loc["HGB", "test_d3"] - t_h.loc[primary, "test_d3"])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    if delta >= 0.10 and lo > 0:
        verdict = "AI_BETTER"
    elif delta <= -0.10 and hi < 0:
        verdict = "AI_WORSE"
    else:
        verdict = "AI_EQUAL"
    flags = ["FA_EXCEEDED"] if t_h.loc["HGB", "test_fa"] > C.FA_FLAG else []

    _csv("v2_t2_results.csv", table)
    _csv("v2_t2_bootstrap.csv", pd.DataFrame({"delta_d3": deltas}))
    _csv("v2_t1_results.csv", t1)
    _csv("v2_ood.csv", table[["method"] + [c for c in table.columns if c.startswith("ood_")]])
    _dump("v2_g2_controls.json", g2)
    _dump("v2_verdict.json", {"T2_verdict": verdict, "flags": flags, "primary_baseline": primary,
                               "b_vib_feature": vib_col, "delta_d3": delta, "ci95": [float(lo), float(hi)],
                               "hgb_test_d3": float(t_h.loc["HGB", "test_d3"]), "hgb_test_fa": float(t_h.loc["HGB", "test_fa"]),
                               "baseline_test_d3": float(t_h.loc[primary, "test_d3"]),
                               "baseline_test_fa": float(t_h.loc[primary, "test_fa"])})
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))
    print(t1.round(3).to_string(index=False))
    print(g2)
    print(verdict, flags, primary, vib_col, round(delta, 3), np.round([lo, hi], 3))


if __name__ == "__main__":
    {"gen": stage_gen, "g0": stage_g0, "g1": stage_g1, "models": stage_models}[sys.argv[1]]()

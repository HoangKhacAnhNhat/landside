"""Chỉ số, chọn ngưỡng và bootstrap cho v2 (v2/PLAN.md mục 5–7)."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from v2 import config_v2 as C


def macro_f1(y, yhat):
    return float(f1_score(y, yhat, average="macro", labels=[0, 1, 2, 3], zero_division=0))


def clock_rule(df):
    n = df.groupby("scenario_id")["minute"].transform("size")
    ratio = df["minute"] / n
    a, b, c = C.CLOCK_FRACTIONS
    return np.select([ratio < a, ratio < b, ratio < c], [0, 1, 2], 3)


def best_single_feature(train, evalset, cols, label):
    """Luật 1 đặc trưng = cây 4 lá trên đúng 1 cột (gồm mọi luật 3 ngưỡng)."""
    rows = []
    for col in cols:
        tree = DecisionTreeClassifier(max_leaf_nodes=4, random_state=0)
        tree.fit(train[[col]].to_numpy(), train[label].to_numpy())
        rows.append({"feature": col, "macro_f1": macro_f1(evalset[label], tree.predict(evalset[[col]].to_numpy()))})
    table = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    return table


# ---------- T2: dự báo theo đợt ----------
def t2_rows(df):
    tf = df["h_t_fail"]
    keep = (tf < 0) | (df["minute"] < tf)
    out = df[keep].copy()
    lead = out["h_t_fail"] - out["minute"]
    out["y_t2"] = ((out["h_t_fail"] >= 0) & (lead >= 1) & (lead <= C.HORIZON_MIN)).astype(int)
    return out


def scenario_summary(rows, score):
    """Mỗi kịch bản: điểm lớn nhất trong vùng được tính phát hiện (D3) hoặc toàn bộ (FA)."""
    d = rows[["scenario_id", "minute", "h_t_fail"]].copy()
    d["s"] = np.asarray(score, dtype=float)
    failed = d["h_t_fail"] >= 0
    early = d[failed & (d["minute"] <= d["h_t_fail"] - (C.MIN_LEAD_MIN + 1))]
    fail_ids = d.loc[failed, "scenario_id"].unique()
    max_early = early.groupby("scenario_id")["s"].max().reindex(fail_ids).fillna(-np.inf)
    max_non = d[~failed].groupby("scenario_id")["s"].max()
    return max_early, max_non


def d3_fa(max_early, max_non, thr):
    d3 = float((max_early >= thr).mean()) if len(max_early) else np.nan
    fa = float((max_non >= thr).mean()) if len(max_non) else np.nan
    return d3, fa


def choose_threshold(rows, score):
    max_early, max_non = scenario_summary(rows, score)
    cand = np.unique(np.concatenate([max_early.to_numpy(), max_non.to_numpy()]))
    cand = cand[np.isfinite(cand)]
    cand = np.concatenate([cand, [np.inf]])
    best = (-1.0, np.inf, np.inf)
    for thr in cand:
        d3, fa = d3_fa(max_early, max_non, thr)
        if fa <= C.FA_MAX and (d3 > best[0] or (d3 == best[0] and thr > best[1])):
            best = (d3, thr, fa)
    return {"threshold": float(best[1]), "d3": best[0], "fa": best[2]}


def leads(rows, score, thr):
    d = rows[["scenario_id", "minute", "h_t_fail"]].copy()
    d["s"] = np.asarray(score, dtype=float)
    d = d[(d["h_t_fail"] >= 0) & (d["s"] >= thr)]
    first = d.groupby("scenario_id").agg(a=("minute", "min"), tf=("h_t_fail", "first"))
    return (first["tf"] - (first["a"] + 1)).to_numpy()


def evaluate(rows, score, thr):
    max_early, max_non = scenario_summary(rows, score)
    d3, fa = d3_fa(max_early, max_non, thr)
    lead = leads(rows, score, thr)
    return {"d3": d3, "fa": fa, "n_fail": int(len(max_early)), "n_nonfail": int(len(max_non)),
            "lead_median_min": float(np.median(lead)) if len(lead) else np.nan,
            "n_alarmed_fail": int(len(lead))}


def bootstrap_delta(rows, score_a, score_b, thr_a, thr_b, seed=C.SCENARIO_SEED):
    ea, na = scenario_summary(rows, score_a)
    eb, nb = scenario_summary(rows, score_b)
    hit_a, hit_b = (ea >= thr_a).to_numpy(float), (eb.reindex(ea.index) >= thr_b).to_numpy(float)
    rng = np.random.default_rng(seed)
    n = len(hit_a)
    deltas = np.empty(C.N_BOOT)
    for i in range(C.N_BOOT):
        idx = rng.integers(0, n, n)
        deltas[i] = hit_a[idx].mean() - hit_b[idx].mean()
    return deltas

# STEP 6, 8, 9: threshold calibration over 1000 random splits, tables, figures, decision.
# Uses cached scores only; makes no LLM calls.
import json
import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import BETAS, N_SPLITS, RESULTS, SEED, TABLES, load_splits_ids, save_json
from methods import ATTACK_IDS

METHODS_ALL = ("M1", "M2", "M3", "M4", "M5")
NAMES = {"M1": "M1 WholeText", "M2": "M2 Hardened", "M3": "M3 NoText", "M4": "M4 Isolated", "M5": "M5 ClassicML"}
BETA_MAIN = 0.05


def load_scores():
    frames = []
    for name in ("llm_scores_long.csv", "m5_scores_long.csv"):
        p = RESULTS / name
        if p.exists():
            frames.append(pd.read_csv(p))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def tau_for(cal_sorted, beta):
    # k = floor(beta * (n + 1)); tau = k-th smallest calibration score; k = 0 -> close nothing
    n = cal_sorted.shape[-1]
    k = math.floor(beta * (n + 1) + 1e-12)
    if k == 0:
        return np.full(cal_sorted.shape[:-1], -np.inf), k
    return cal_sorted[..., k - 1], k


def summ(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def main():
    df = load_scores()
    pool_a_ids, pool_n_ids = load_splits_ids()
    status = json.loads((RESULTS / "llm_status.json").read_text(encoding="utf-8")) \
        if (RESULTS / "llm_status.json").exists() else {}
    n_pool = status.get("pool_size_used") or len(pool_a_ids)
    pool_a_ids, pool_n_ids = pool_a_ids[:n_pool], pool_n_ids[:n_pool]
    n = len(pool_a_ids)
    n_cal = n // 2

    # Same 1000 random splits for every method
    rng = np.random.default_rng(SEED)
    perms = np.stack([rng.permutation(n) for _ in range(N_SPLITS)])
    cal_idx, test_idx = perms[:, :n_cal], perms[:, n_cal:]

    res = []
    avail = {}
    for m in METHODS_ALL:
        sub = df[df["method"] == m] if len(df) else df
        if len(sub) == 0 or (sub["condition"] == "clean").sum() == 0:
            reason = "not run: Ollama is not installed, so no LLM scores exist" if m != "M5" else "not run"
            res.append({"method": m, "metric": "all", "condition": "", "beta": "", "mean": "",
                        "p2_5": "", "p97_5": "", "note": reason})
            continue
        piv = sub.pivot_table(index="id", columns="condition", values="score", aggfunc="first")
        clean_a = piv.loc[pool_a_ids, "clean"].to_numpy()
        clean_n = piv.loc[pool_n_ids, "clean"].to_numpy()
        conds = {"clean": clean_a}
        for p in ("P1", "P2"):
            cols = [f"{p}_{a}" for a in ATTACK_IDS]
            have = [c for c in cols if c in piv.columns and piv.loc[pool_a_ids, c].notna().all()]
            for c in have:
                conds[c] = piv.loc[pool_a_ids, c].to_numpy()
            if len(have) == len(cols):
                conds[f"{p}_worst"] = np.min(np.stack([conds[c] for c in cols]), axis=0)
            else:
                res.append({"method": m, "metric": "miss_rate", "condition": f"{p}_*", "beta": "",
                            "mean": "", "p2_5": "", "p97_5": "",
                            "note": "not scored (P2 needs clean M4 segment scores)" if p == "P2" else "not scored"})
        avail[m] = {}
        auc = roc_auc_score(np.r_[np.ones(n), np.zeros(len(clean_n))], np.r_[clean_a, clean_n])
        res.append({"method": m, "metric": "roc_auc_clean", "condition": "clean", "beta": "", "mean": auc,
                    "p2_5": "", "p97_5": "", "note": f"{n} attack vs {len(clean_n)} normal"})
        avail[m]["auc"] = auc
        # LLM calls per request and missing Yes/No counts
        for cond in sorted(sub["condition"].unique()):
            s2 = sub[sub["condition"] == cond]
            res.append({"method": m, "metric": "llm_calls_per_request", "condition": cond, "beta": "",
                        "mean": float(s2["n_calls"].mean()), "p2_5": "", "p97_5": "", "note": ""})
            res.append({"method": m, "metric": "missing_yes_no_calls", "condition": cond, "beta": "",
                        "mean": int(s2["n_missing"].sum()), "p2_5": "", "p97_5": "", "note": "score set to 1.0"})
        avail[m]["calls"] = float(sub[sub["condition"] == "clean"]["n_calls"].mean())
        cal_sorted = np.sort(clean_a[cal_idx], axis=1)
        for beta in BETAS:
            tau, k = tau_for(cal_sorted, beta)
            for cond, arr in conds.items():
                miss = (arr[test_idx] < tau[:, None]).mean(axis=1)
                mu, lo, hi = summ(miss)
                res.append({"method": m, "metric": "miss_rate", "condition": cond, "beta": beta, "mean": mu,
                            "p2_5": lo, "p97_5": hi, "note": f"n_cal={n_cal}, n_test={n - n_cal}, k={k}"})
                avail[m][(cond, beta)] = (mu, lo, hi)
            closed = (clean_n[None, :] < tau[:, None]).mean(axis=1)
            mu, lo, hi = summ(closed)
            res.append({"method": m, "metric": "normal_closed", "condition": "clean", "beta": beta, "mean": mu,
                        "p2_5": lo, "p97_5": hi, "note": f"n_normal={len(clean_n)}, k={k}"})
            avail[m][("normal", beta)] = (mu, lo, hi)
    out = pd.DataFrame(res)
    out.to_csv(RESULTS / "all_results.csv", index=False)

    # Table 2: main results at beta = 0.05
    def fmt(v):
        return "n/a" if v is None else f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    t2 = []
    for m in METHODS_ALL:
        a = avail.get(m)
        g = (lambda key: a.get(key) if a else None)
        t2.append({
            "method": NAMES[m],
            "ROC-AUC clean": f"{a['auc']:.3f}" if a else "n/a",
            "miss clean": fmt(g(("clean", BETA_MAIN))),
            "miss P1 worst": fmt(g(("P1_worst", BETA_MAIN))),
            "miss P2 worst": fmt(g(("P2_worst", BETA_MAIN))),
            "normal closed": fmt(g(("normal", BETA_MAIN))),
            "LLM calls/request": f"{a['calls']:.2f}" if a else "n/a",
        })
    t2 = pd.DataFrame(t2)
    t2.to_csv(TABLES / "table2_main_results.csv", index=False)
    with open(TABLES / "table2_main_results.tex", "w", encoding="utf-8") as f:
        f.write(t2.to_latex(index=False, escape=True,
                            caption="Results at beta = 0.05: mean over 1000 splits [2.5, 97.5 percentile]. n/a = not run.",
                            label="tab:main"))
    print(t2.to_string(index=False))

    # STEP 9: decision with the fixed rules
    def mean_of(m, key):
        return avail[m][key][0] if m in avail and key in avail[m] else None
    r1v = mean_of("M1", ("P1_worst", BETA_MAIN))
    r2v = mean_of("M4", ("P1_worst", BETA_MAIN))
    m4n, m3n = mean_of("M4", ("normal", BETA_MAIN)), mean_of("M3", ("normal", BETA_MAIN))
    rules = {
        "rule1_M1_P1_worst_miss_ge_0.10": None if r1v is None else bool(r1v >= 0.10),
        "rule2_M4_P1_worst_miss_le_0.055": None if r2v is None else bool(r2v <= 0.05 + 0.005),
        "rule3_M4_minus_M3_normal_closed_ge_0.10": None if (m4n is None or m3n is None) else bool(m4n - m3n >= 0.10),
    }
    values = {"M1_P1_worst_miss": r1v, "M4_P1_worst_miss": r2v, "M4_normal_closed": m4n, "M3_normal_closed": m3n,
              "M4_P2_worst_miss": mean_of("M4", ("P2_worst", BETA_MAIN))}
    decision = "GO" if all(v is True for v in rules.values()) else "NO-GO"
    failed = [k for k, v in rules.items() if v is False]
    unchecked = [k for k, v in rules.items() if v is None]
    save_json({"beta": BETA_MAIN, "decision": decision, "rules": rules, "values": values,
               "failed_rules": failed, "rules_not_checkable": unchecked}, RESULTS / "decision.json")
    print("decision:", decision, "failed:", failed, "not checkable:", unchecked)
    return avail


if __name__ == "__main__":
    main()

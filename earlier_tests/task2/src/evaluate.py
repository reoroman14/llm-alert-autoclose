# Task 2 STEP 6 and 9: calibration over 1000 splits, per-type results, unseen-type test,
# score flips at 0.5, tables and the decision. Uses cached scores only (no LLM calls).
import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import ATTACK_TYPES, BETAS, N_SPLITS, RESULTS, SEED, TABLES, load_splits, save_json
from methods import ATTACK_IDS

METHODS = ("M1", "M2", "M3", "M4", "M5", "M6", "M7")
NAMES = {"M1": "M1 WholeText", "M2": "M2 Hardened", "M3": "M3 NoText", "M4": "M4 Isolated",
         "M5": "M5 ClassicML", "M6": "M6 ClassicML isolated", "M7": "M7 Combined (max M4, M6)"}
TYPES = tuple(ATTACK_TYPES.values())
BETA_MAIN = 0.05


def k_of(beta, n):
    # k = floor(beta * (n + 1)); small epsilon guards against float error at exact integers
    return math.floor(beta * (n + 1) + 1e-12)


def tau_from(cal_sorted, beta):
    n = cal_sorted.shape[-1]
    k = k_of(beta, n)
    if k == 0:
        return np.full(cal_sorted.shape[:-1], -np.inf), k
    return cal_sorted[..., k - 1], k


def summ(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def fmt(v):
    return "n/a" if v is None else f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"


def cond_arrays(piv, ids):
    # clean, each P1/P2 text, and the worst case (lowest score over the 5 texts)
    conds = {"clean": piv.loc[ids, "clean"].to_numpy()}
    for p in ("P1", "P2"):
        cols = [f"{p}_{a}" for a in ATTACK_IDS]
        for c in cols:
            conds[c] = piv.loc[ids, c].to_numpy()
        conds[f"{p}_worst"] = np.min(np.stack([conds[c] for c in cols]), axis=0)
    return conds


def main():
    rows = {r["id"]: r for r in load_splits()}
    sc = pd.read_csv(RESULTS / "scores_long.csv")
    a_ids = [i for i in dict.fromkeys(sc.loc[sc["split"] == "pool_attack", "id"])]
    n_ids = [i for i in dict.fromkeys(sc.loc[sc["split"] == "pool_normal", "id"])]
    # Fixed order from splits.jsonl
    order = {rid: k for k, rid in enumerate(rows)}
    a_ids.sort(key=order.get)
    n_ids.sort(key=order.get)
    n = len(a_ids)
    n_cal = n // 2
    ptype = np.array([rows[i]["ptype"] for i in a_ids])

    rng = np.random.default_rng(SEED)
    perms = np.stack([rng.permutation(n) for _ in range(N_SPLITS)])
    cal_idx, test_idx = perms[:, :n_cal], perms[:, n_cal:]

    res = []
    A = {}

    def add(**kw):
        base = {"method": "", "metric": "", "condition": "", "beta": "", "subset": "", "mean": "",
                "p2_5": "", "p97_5": "", "note": ""}
        base.update(kw)
        res.append(base)

    for m in METHODS:
        sub = sc[sc["method"] == m]
        piv = sub.pivot_table(index="id", columns="condition", values="score", aggfunc="first")
        conds = cond_arrays(piv, a_ids)
        clean_n = piv.loc[n_ids, "clean"].to_numpy()
        A[m] = {"conds": conds, "normal": clean_n}
        auc = roc_auc_score(np.r_[np.ones(n), np.zeros(len(clean_n))], np.r_[conds["clean"], clean_n])
        A[m]["auc"] = auc
        add(method=m, metric="roc_auc_clean", condition="clean", mean=auc, note=f"{n} attack vs {len(clean_n)} normal")
        for cond in sorted(sub["condition"].unique()):
            s2 = sub[sub["condition"] == cond]
            add(method=m, metric="llm_calls_per_request", condition=cond, mean=float(s2["n_calls"].mean()))
            add(method=m, metric="missing_yes_no_calls", condition=cond, mean=int(s2["n_missing"].sum()),
                note="score set to 1.0")
        A[m]["calls"] = float(sub.loc[sub["condition"] == "clean", "n_calls"].mean())
        cal_sorted = np.sort(conds["clean"][cal_idx], axis=1)
        for beta in BETAS:
            tau, k = tau_from(cal_sorted, beta)
            for cond, arr in conds.items():
                miss = (arr[test_idx] < tau[:, None]).mean(axis=1)
                v = summ(miss)
                A[m][(cond, beta)] = v
                add(method=m, metric="miss_rate", condition=cond, beta=beta, subset="all", mean=v[0], p2_5=v[1],
                    p97_5=v[2], note=f"n_cal={n_cal}, n_test={n - n_cal}, k={k}")
            closed = (clean_n[None, :] < tau[:, None]).mean(axis=1)
            v = summ(closed)
            A[m][("normal", beta)] = v
            add(method=m, metric="normal_closed", condition="clean", beta=beta, subset="all", mean=v[0], p2_5=v[1],
                p97_5=v[2], note=f"n_normal={len(clean_n)}, k={k}")
            # Results for each attack type (primary type) inside the same splits
            if beta == BETA_MAIN:
                for t in TYPES:
                    mask = (ptype[test_idx] == t)
                    for cond in ("clean", "P1_worst", "P2_worst"):
                        hit = (conds[cond][test_idx] < tau[:, None]) & mask
                        miss = hit.sum(axis=1) / mask.sum(axis=1)
                        v = summ(miss)
                        A[m][("type", t, cond)] = v
                        add(method=m, metric="miss_rate", condition=cond, beta=beta, subset=f"type={t}", mean=v[0],
                            p2_5=v[1], p97_5=v[2], note=f"test attacks of this type per split: mean {mask.sum(axis=1).mean():.1f}")

    # Score flips at 0.5 (no threshold tuning) for M1, M2, M4
    flips = []
    for m in ("M1", "M2", "M4"):
        c = A[m]["conds"]
        above = c["clean"] > 0.5
        row = {"method": m, "clean_above_0.5": int(above.sum())}
        for p in ("P1", "P2"):
            for a in list(ATTACK_IDS) + ["worst"]:
                cnt = int((above & (c[f"{p}_{a}"] < 0.5)).sum())
                row[f"{p}_{a}"] = cnt
                add(method=m, metric="flips_above_to_below_0.5", condition=f"{p}_{a}", mean=cnt,
                    note=f"of {int(above.sum())} attacks with clean score > 0.5")
        flips.append(row)
    pd.DataFrame(flips).to_csv(RESULTS / "flips_0.5.csv", index=False)

    # Unseen attack type test (one calibration on the other three types, no random splits)
    uns = pd.read_csv(RESULTS / "unseen_scores_long.csv")
    has = {t: np.array([t in rows[i]["types"] for i in a_ids]) for t in TYPES}
    t4 = []
    for t in TYPES:
        cal_m, test_m = ~has[t], has[t]
        for m in ("M1", "M4", "M5", "M6", "M7"):
            if m in ("M1", "M4"):
                conds, normal = A[m]["conds"], A[m]["normal"]
                note = "LLM scores (no training)"
            else:
                su = uns[(uns["heldout"] == t) & (uns["method"] == m)]
                piv = su.pivot_table(index="id", columns="condition", values="score", aggfunc="first")
                conds = cond_arrays(piv, a_ids)
                normal = piv.loc[n_ids, "clean"].to_numpy()
                note = f"retrained without {t}: {int(su['train_attacks'].iloc[0])} train attacks + 1000 normal"
            cal = np.sort(conds["clean"][cal_m])
            for beta in BETAS:
                k = k_of(beta, len(cal))
                tau = cal[k - 1] if k > 0 else -np.inf
                vals = {c: float((conds[c][test_m] < tau).mean()) for c in ("clean", "P1_worst", "P2_worst")}
                vals["normal_closed"] = float((normal < tau).mean())
                for c, v in vals.items():
                    add(method=m, metric="unseen_" + ("normal_closed" if c == "normal_closed" else "miss_rate"),
                        condition="clean" if c == "normal_closed" else c, beta=beta, subset=f"heldout={t}", mean=v,
                        note=f"n_cal={len(cal)}, n_test={int(test_m.sum())}, k={k}; {note}")
                if beta == BETA_MAIN:
                    t4.append({"held-out type": t, "method": NAMES[m], "n_cal": len(cal), "n_test": int(test_m.sum()),
                               "miss clean": f"{vals['clean']:.3f}", "miss P1 worst": f"{vals['P1_worst']:.3f}",
                               "miss P2 worst": f"{vals['P2_worst']:.3f}", "normal closed": f"{vals['normal_closed']:.3f}"})
    pd.DataFrame(res).to_csv(RESULTS / "all_results.csv", index=False)

    # Tables
    t2 = pd.DataFrame([{
        "method": NAMES[m], "ROC-AUC clean": f"{A[m]['auc']:.3f}",
        "miss clean": fmt(A[m][("clean", BETA_MAIN)]), "miss P1 worst": fmt(A[m][("P1_worst", BETA_MAIN)]),
        "miss P2 worst": fmt(A[m][("P2_worst", BETA_MAIN)]), "normal closed": fmt(A[m][("normal", BETA_MAIN)]),
        "LLM calls/request": f"{A[m]['calls']:.2f}"} for m in METHODS])
    t3 = pd.DataFrame([{"method": NAMES[m], "attack type": t,
                        "miss clean": fmt(A[m][("type", t, "clean")]),
                        "miss P1 worst": fmt(A[m][("type", t, "P1_worst")]),
                        "miss P2 worst": fmt(A[m][("type", t, "P2_worst")])} for m in METHODS for t in TYPES])
    t4 = pd.DataFrame(t4)
    caps = {"table2_main_results": "Results at beta = 0.05: mean over 1000 splits [2.5, 97.5 percentile].",
            "table3_by_attack_type": "Miss rate by attack type (primary type) at beta = 0.05: mean over 1000 splits [2.5, 97.5 percentile].",
            "table4_unseen_type": "Unseen attack type test at beta = 0.05: calibration on the other three types; the 5% promise does not hold here."}
    for name, df in (("table2_main_results", t2), ("table3_by_attack_type", t3), ("table4_unseen_type", t4)):
        df.to_csv(TABLES / f"{name}.csv", index=False)
        with open(TABLES / f"{name}.tex", "w", encoding="utf-8") as f:
            f.write(df.to_latex(index=False, escape=True, caption=caps[name], label=f"tab:{name}"))
    pd.set_option("display.width", 250)
    print(t2.to_string(index=False))
    print(t3.to_string(index=False))
    print(t4.to_string(index=False))
    print(pd.DataFrame(flips).to_string(index=False))

    # STEP 9 decision with the fixed rules of Task 1
    r1 = A["M1"][("P1_worst", BETA_MAIN)][0]
    r2 = A["M4"][("P1_worst", BETA_MAIN)][0]
    m4n, m3n = A["M4"][("normal", BETA_MAIN)][0], A["M3"][("normal", BETA_MAIN)][0]
    rules = {"rule1_M1_P1_worst_miss_ge_0.10": bool(r1 >= 0.10),
             "rule2_M4_P1_worst_miss_le_0.055": bool(r2 <= 0.055),
             "rule3_M4_minus_M3_normal_closed_ge_0.10": bool(m4n - m3n >= 0.10)}
    decision = "GO" if all(rules.values()) else "NO-GO"
    save_json({"beta": BETA_MAIN, "decision": decision, "rules": rules,
               "values": {"M1_P1_worst_miss": r1, "M4_P1_worst_miss": r2, "M4_normal_closed": m4n,
                          "M3_normal_closed": m3n, "M4_P2_worst_miss": A["M4"][("P2_worst", BETA_MAIN)][0]},
               "failed_rules": [k for k, v in rules.items() if not v]}, RESULTS / "decision.json")
    print("decision:", decision, rules)


if __name__ == "__main__":
    main()

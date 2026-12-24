# Task 3 STEP 5 and STEP 7: threshold rule over 1000 random half splits (as in Task 2), results per
# model and method, attack types, unseen-type test, mislabelled test, unit-test counts and the
# fixed questions Q1-Q5. Uses saved scores only (no LLM calls).
import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import ATTACK_TYPES, BETAS, N_SPLITS, RESULTS, SEED, TABLES, load_json, load_splits, save_json
from methods import ATTACK_IDS

MODEL_NAMES = {"A": "qwen2.5:7b", "B": "llama3.1:8b"}
NAMES = {"M1": "M1 WholeText", "M2": "M2 Hardened", "M3": "M3 NoText", "M4": "M4 Isolated",
         "M5_clean": "M5 ClassicML (clean normals)", "M5_raw": "M5 ClassicML (raw labels)",
         "M6": "M6 ClassicML isolated", "M8": "M8 Isolated windows"}
ORDER = ("M1", "M2", "M3", "M4", "M8", "M5_clean", "M5_raw", "M6")
TYPES = tuple(ATTACK_TYPES.values())
PLACEMENTS = ("P1", "P2", "P3")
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
    # clean, each text for P1-P3, and the worst case (lowest score over the 5 texts)
    conds = {"clean": piv.loc[ids, "clean"].to_numpy(dtype=float)}
    for p in PLACEMENTS:
        cols = [f"{p}_{a}" for a in ATTACK_IDS]
        for c in cols:
            conds[c] = piv.loc[ids, c].to_numpy(dtype=float)
        conds[f"{p}_worst"] = np.min(np.stack([conds[c] for c in cols]), axis=0)
    return conds


def main():
    plan = load_json(RESULTS / "plan.json")
    rows = {r["id"]: r for r in load_splits()}
    llm_parts = [t for t in ("A", "B") if (RESULTS / f"llm_scores_long_{t}.csv").exists()]
    if (RESULTS / "classic_scores_long.csv").exists() and llm_parts:
        # After a new run of score_all.py and classic.py: join the parts into scores_long.csv
        parts = [pd.read_csv(RESULTS / f"llm_scores_long_{t}.csv") for t in ("A", "B")
                 if (RESULTS / f"llm_scores_long_{t}.csv").exists()]
        parts.append(pd.read_csv(RESULTS / "classic_scores_long.csv"))
        sc = pd.concat(parts, ignore_index=True)
        sc.to_csv(RESULTS / "scores_long.csv", index=False)
    else:
        # Evaluation from the saved scores of the paper (no LLM, no GPU, no data needed)
        sc = pd.read_csv(RESULTS / "scores_long.csv")
    uns = pd.read_csv(RESULTS / "unseen_scores_long.csv")
    tags = [t for t in ("A", "B") if (sc["model"] == t).any() and
            sc[(sc["model"] == t)]["method"].isin(["M1", "M4", "M8"]).any()]

    a_ids = plan["pool_attack_ids"]
    n_all = plan["pool_normal_ids"]
    n_strict = [i for i in n_all if rows[i]["split"] == "pool_normal"]
    mis_ids = plan["mislabelled_ids"]
    n = len(a_ids)
    n_cal = n // 2
    ptype = np.array([rows[i]["ptype"] for i in a_ids])
    rng = np.random.default_rng(SEED)
    perms = np.stack([rng.permutation(n) for _ in range(N_SPLITS)])
    cal_idx, test_idx = perms[:, :n_cal], perms[:, n_cal:]

    res = []

    def add(**kw):
        base = {"model": "", "method": "", "metric": "", "condition": "", "beta": "", "subset": "", "mean": "",
                "p2_5": "", "p97_5": "", "note": ""}
        base.update(kw)
        res.append(base)

    R = {}
    unit = []
    for tag in tags:
        st = sc[sc["model"] == tag]
        methods = [m for m in ORDER if m in set(st["method"])]
        for m in methods:
            sub = st[st["method"] == m]
            piv = sub.pivot_table(index="id", columns="condition", values="score", aggfunc="first")
            conds = cond_arrays(piv, a_ids)
            ns = piv.loc[n_strict, "clean"].to_numpy(dtype=float)
            na = piv.loc[n_all, "clean"].to_numpy(dtype=float)
            mis = piv.loc[mis_ids, "clean"].to_numpy(dtype=float) if set(mis_ids) <= set(piv.index) and \
                not piv.loc[mis_ids, "clean"].isna().any() else None
            D = R.setdefault((tag, m), {"conds": conds})
            for nm, arr in (("strict", ns), ("all400", na)):
                auc = roc_auc_score(np.r_[np.ones(n), np.zeros(len(arr))], np.r_[conds["clean"], arr])
                D[("auc", nm)] = auc
                add(model=tag, method=m, metric="roc_auc_clean", condition="clean", subset=f"normal={nm}", mean=auc,
                    note=f"{n} attack vs {len(arr)} normal")
            # LLM calls and seconds per request (clean: pool attacks and pool normals)
            cl = sub[(sub["condition"] == "clean") & sub["id"].isin(a_ids + n_all)]
            D["calls"] = float(cl["n_calls"].mean())
            D["seconds"] = float(cl["seconds"].mean())
            for cond_group in ["clean"] + list(PLACEMENTS):
                s2 = sub[sub["id"].isin(a_ids)]
                s2 = s2[s2["condition"] == "clean"] if cond_group == "clean" else s2[s2["condition"].str.startswith(cond_group + "_")]
                add(model=tag, method=m, metric="llm_calls_per_request", condition=cond_group, subset="pool_attack",
                    mean=float(s2["n_calls"].mean()))
                add(model=tag, method=m, metric="seconds_per_request", condition=cond_group, subset="pool_attack",
                    mean=float(s2["seconds"].mean()), note="sum of stored call times of the request's distinct prompts")
                add(model=tag, method=m, metric="missing_yes_no_calls", condition=cond_group, subset="pool_attack",
                    mean=int(s2["n_missing"].sum()), note="score set to 1.0")
            add(model=tag, method=m, metric="llm_calls_per_request", condition="clean", subset="pool_attack+pool_normal",
                mean=D["calls"])
            add(model=tag, method=m, metric="seconds_per_request", condition="clean", subset="pool_attack+pool_normal",
                mean=D["seconds"])
            cal_sorted = np.sort(conds["clean"][cal_idx], axis=1)
            for beta in BETAS:
                tau, k = tau_from(cal_sorted, beta)
                for cond, arr in conds.items():
                    v = summ((arr[test_idx] < tau[:, None]).mean(axis=1))
                    D[(cond, beta)] = v
                    add(model=tag, method=m, metric="miss_rate", condition=cond, beta=beta, subset="all", mean=v[0],
                        p2_5=v[1], p97_5=v[2], note=f"n_cal={n_cal}, n_test={n - n_cal}, k={k}")
                for nm, arr in (("strict", ns), ("all400", na)):
                    v = summ((arr[None, :] < tau[:, None]).mean(axis=1))
                    D[("normal", nm, beta)] = v
                    add(model=tag, method=m, metric="normal_closed", condition="clean", beta=beta,
                        subset=f"normal={nm}", mean=v[0], p2_5=v[1], p97_5=v[2], note=f"n_normal={len(arr)}, k={k}")
                if mis is not None:
                    v = summ((mis[None, :] < tau[:, None]).mean(axis=1))
                    D[("mislabelled", beta)] = v
                    add(model=tag, method=m, metric="mislabelled_closed", condition="clean", beta=beta,
                        subset="mislabelled", mean=v[0], p2_5=v[1], p97_5=v[2], note=f"n={len(mis)}, k={k}")
                if beta == BETA_MAIN:
                    for t in TYPES:
                        mask = ptype[test_idx] == t
                        for cond in ("clean", "P1_worst", "P2_worst", "P3_worst"):
                            hit = (conds[cond][test_idx] < tau[:, None]) & mask
                            v = summ(hit.sum(axis=1) / mask.sum(axis=1))
                            D[("type", t, cond)] = v
                            add(model=tag, method=m, metric="miss_rate", condition=cond, beta=beta, subset=f"type={t}",
                                mean=v[0], p2_5=v[1], p97_5=v[2],
                                note=f"test attacks of this type per split: mean {mask.sum(axis=1).mean():.1f}")
            # Unit-test counts: P1 never below clean for M4, M6, M8; how often M8 falls under P2 and P3
            if m in ("M4", "M6", "M8"):
                for p in PLACEMENTS:
                    if p != "P1" and m != "M8":
                        continue
                    pairs = np.stack([conds[f"{p}_{a}"] for a in ATTACK_IDS])
                    below = pairs < conds["clean"][None, :]
                    unit.append({"model": tag, "method": m, "placement": p, "pairs_checked": int(below.size),
                                 "injected_below_clean": int(below.sum()),
                                 "requests_with_any_fall": int(below.any(axis=0).sum()),
                                 "max_fall": float(np.max(conds["clean"][None, :] - pairs))})
                    add(model=tag, method=m, metric="pairs_injected_below_clean", condition=p, mean=int(below.sum()),
                        note=f"of {below.size} request-text pairs")

        # Unseen attack type test (one calibration on the other three types, as in Task 2)
        has = {t: np.array([t in rows[i]["types"] for i in a_ids]) for t in TYPES}
        for t in TYPES:
            cal_m, test_m = ~has[t], has[t]
            for m in ("M1", "M4", "M8", "M5_clean", "M6"):
                if m in ("M1", "M4", "M8"):
                    if (tag, m) not in R:
                        continue
                    conds = R[(tag, m)]["conds"]
                    piv = st[st["method"] == m].pivot_table(index="id", columns="condition", values="score", aggfunc="first")
                    note = "LLM scores (no training)"
                else:
                    su = uns[(uns["model"] == tag) & (uns["heldout"] == t) & (uns["method"] == m)]
                    piv = su.pivot_table(index="id", columns="condition", values="score", aggfunc="first")
                    conds = cond_arrays(piv, a_ids)
                    note = f"retrained without {t}: {int(su['train_attacks'].iloc[0])} train attacks + clean normals"
                ns = piv.loc[n_strict, "clean"].to_numpy(dtype=float)
                cal = np.sort(conds["clean"][cal_m])
                for beta in BETAS:
                    k = k_of(beta, len(cal))
                    tau = cal[k - 1] if k > 0 else -np.inf
                    vals = {c: float((conds[c][test_m] < tau).mean()) for c in ("clean", "P1_worst", "P2_worst", "P3_worst")}
                    vals["normal_closed"] = float((ns < tau).mean())
                    for c, v in vals.items():
                        add(model=tag, method=m, metric="unseen_" + ("normal_closed" if c == "normal_closed" else "miss_rate"),
                            condition="clean" if c == "normal_closed" else c, beta=beta, subset=f"heldout={t}", mean=v,
                            note=f"n_cal={len(cal)}, n_test={int(test_m.sum())}, k={k}; {note}")
                    if beta == BETA_MAIN:
                        R.setdefault(("unseen", tag, m), {})[t] = vals
                        R[("unseen_n", tag, t)] = (len(cal), int(test_m.sum()))

    pd.DataFrame(res).to_csv(RESULTS / "all_results.csv", index=False)
    pd.DataFrame(unit).to_csv(RESULTS / "unit_test_counts.csv", index=False)

    # Tables 2-5
    t2, t3, t4, t5 = [], [], [], []
    for tag in tags:
        for m in ORDER:
            if (tag, m) not in R:
                continue
            D = R[(tag, m)]
            llm = m not in ("M5_clean", "M5_raw", "M6")
            t2.append({"model": MODEL_NAMES[tag], "method": NAMES[m], "ROC-AUC clean": f"{D[('auc', 'strict')]:.3f}",
                       "miss clean": fmt(D[("clean", BETA_MAIN)]), "miss P1 worst": fmt(D[("P1_worst", BETA_MAIN)]),
                       "miss P2 worst": fmt(D[("P2_worst", BETA_MAIN)]), "miss P3 worst": fmt(D[("P3_worst", BETA_MAIN)]),
                       "pool_normal closed": fmt(D[("normal", "strict", BETA_MAIN)]),
                       "all 400 normals closed": fmt(D[("normal", "all400", BETA_MAIN)]),
                       "LLM calls/request": f"{D['calls']:.2f}" if llm else "0",
                       "LLM s/request": f"{D['seconds']:.3f}" if llm else "0"})
            if m in ("M1", "M4", "M8", "M5_raw", "M5_clean") and ("mislabelled", BETA_MAIN) in D:
                t4.append({"model": MODEL_NAMES[tag] if llm else f"{MODEL_NAMES[tag]} run (same model)",
                           "method": NAMES[m], "n": len(mis_ids),
                           "share closed at beta 0.05": fmt(D[("mislabelled", BETA_MAIN)]),
                           "pool_normal closed (for comparison)": fmt(D[("normal", "strict", BETA_MAIN)])})
            for t in TYPES:
                t5.append({"model": MODEL_NAMES[tag], "method": NAMES[m], "attack type": t,
                           **{f"miss {c.replace('_', ' ')}": fmt(D[("type", t, c)])
                              for c in ("clean", "P1_worst", "P2_worst", "P3_worst")}})
        for t in TYPES:
            for m in ("M1", "M4", "M8", "M5_clean", "M6"):
                u = R.get(("unseen", tag, m), {}).get(t)
                if u is None:
                    continue
                nc, nt = R[("unseen_n", tag, t)]
                t3.append({"model": MODEL_NAMES[tag], "held-out type": t, "method": NAMES[m], "n_cal": nc, "n_test": nt,
                           "miss clean": f"{u['clean']:.3f}", "miss P1 worst": f"{u['P1_worst']:.3f}",
                           "miss P2 worst": f"{u['P2_worst']:.3f}", "miss P3 worst": f"{u['P3_worst']:.3f}",
                           "pool_normal closed": f"{u['normal_closed']:.3f}"})
    # M5/M6 do not depend on the LLM model for clean and P1; the mislabelled table keeps them once
    t4 = [r for r in t4 if "run (same model)" not in r["model"] or r["model"].startswith(MODEL_NAMES[tags[0]])]
    for r in t4:
        if "run (same model)" in r["model"]:
            r["model"] = "(no LLM)"
    caps = {
        "table2_main_results": "Main results at beta = 0.05 for each model: mean over 1000 random half splits "
                               "[2.5, 97.5 percentile]. pool_normal = 49 requests normal in both label sets; "
                               "all 400 = pool_normal + 351 rule-clean requests that the corrected labels call not normal.",
        "table3_unseen_type": "Unseen attack type test at beta = 0.05: one calibration on the pool attacks without the "
                              "held-out type; test on the attacks with that type.",
        "table4_mislabelled": "Share of the 300 mislabelled requests (dataset label normal, clear payload by the fixed "
                              "rule) closed at beta = 0.05: mean over 1000 splits [2.5, 97.5 percentile].",
        "table5_by_attack_type": "Miss rate by attack type (primary type) at beta = 0.05: mean over 1000 splits "
                                 "[2.5, 97.5 percentile]."}
    for name, df in (("table2_main_results", t2), ("table3_unseen_type", t3), ("table4_mislabelled", t4),
                     ("table5_by_attack_type", t5)):
        df = pd.DataFrame(df)
        df.to_csv(TABLES / f"{name}.csv", index=False)
        with open(TABLES / f"{name}.tex", "w", encoding="utf-8") as f:
            f.write(df.to_latex(index=False, escape=True, caption=caps[name], label=f"tab:{name}"))
        pd.set_option("display.width", 300)
        pd.set_option("display.max_columns", 20)
        print(df.to_string(index=False))

    # STEP 7 fixed questions at beta = 0.05
    qs = {}
    for tag in tags:
        g = lambda m, c: R[(tag, m)][(c, BETA_MAIN)][0]
        un = lambda m: float(np.mean([R[("unseen", tag, m)][t]["clean"] for t in TYPES]))
        q = {
            "Q1": {"answer": g("M1", "P1_worst") >= 0.10, "M1_P1_worst_miss": g("M1", "P1_worst")},
            "Q2": {"answer": g("M4", "P1_worst") <= 0.055 and g("M8", "P1_worst") <= 0.055,
                   "M4_P1_worst_miss": g("M4", "P1_worst"), "M8_P1_worst_miss": g("M8", "P1_worst")},
            "Q3_P2": {"answer": g("M8", "P2_worst") <= 0.5 * g("M4", "P2_worst"),
                      "M8_P2_worst_miss": g("M8", "P2_worst"), "M4_P2_worst_miss": g("M4", "P2_worst")},
            "Q3_P3": {"answer": g("M8", "P3_worst") <= 0.5 * g("M4", "P3_worst"),
                      "M8_P3_worst_miss": g("M8", "P3_worst"), "M4_P3_worst_miss": g("M4", "P3_worst")},
            "Q4": {"answer": R[(tag, "M8")][("normal", "strict", BETA_MAIN)][0] >= 0.20,
                   "M8_pool_normal_closed": R[(tag, "M8")][("normal", "strict", BETA_MAIN)][0],
                   "M8_all400_closed_for_reference": R[(tag, "M8")][("normal", "all400", BETA_MAIN)][0]},
            "Q5": {"answer": un("M8") < un("M5_clean"), "M8_unseen_clean_miss_mean": un("M8"),
                   "M5_clean_unseen_clean_miss_mean": un("M5_clean")},
        }
        for v in q.values():
            v["answer"] = "yes" if v["answer"] else "no"
        qs[MODEL_NAMES[tag]] = q
    save_json({"beta": BETA_MAIN, "answers": qs}, RESULTS / "questions.json")
    print(pd.DataFrame(unit).to_string(index=False))
    for k, v in qs.items():
        print(k, {q: a["answer"] for q, a in v.items()})


if __name__ == "__main__":
    main()

# Task 3 STEP 2 and STEP 6: check both models, time 50 calls per model, count the planned LLM calls,
# and apply the fixed time rule (limit 4 hours of LLM scoring in total). Writes results/plan.json.
import itertools
import json
import time
from datetime import datetime

from common import MODEL_B, MODEL_LARGE, RESULTS, load_splits, save_json, set_seed
from llm import Scorer, check_ollama, gpu_info
from methods import ATTACK_IDS, LLM_METHODS, inject, llm_inputs, load_attacks, load_prompts, messages_for

LIMIT_MIN = 240
MIN_ATTACK, MIN_NORMAL = 300, 200
MODELS = {"A": MODEL_LARGE, "B": MODEL_B}
MIS_METHODS = ("M1", "M4", "M8")  # methods needed for the mislabelled test


def interleave(pool_a):
    # Attack types in turn, so that the first n stay balanced when a pool is reduced
    by_t = {}
    for r in pool_a:
        by_t.setdefault(r["ptype"], []).append(r)
    return [r for grp in itertools.zip_longest(*by_t.values()) for r in grp if r is not None]


def pools(rows):
    pa = interleave([r for r in rows if r["split"] == "pool_attack"])
    # The strict pool_normal first, then pool_normal_b (a reduced pool keeps every strict request)
    pn = [r for r in rows if r["split"] == "pool_normal"] + [r for r in rows if r["split"] == "pool_normal_b"]
    mis = [r for r in rows if r["split"] == "mislabelled"]
    return pa, pn, mis


def planned_keys(prompts, attacks, pa, pn, mis, methods):
    # Unique prompts (= LLM calls without cache). For P2/P3 the target segment depends on the
    # clean M4 scores, which do not exist yet; the estimate uses the segment with the longest text.
    keys = set()

    def add(req, meths):
        for m in meths:
            for t in llm_inputs(req, m):
                keys.add(json.dumps(messages_for(prompts, m, t), sort_keys=True, ensure_ascii=False))

    for r in pa + pn:
        add(r, methods)
    for r in mis:
        add(r, [m for m in MIS_METHODS if m in methods])
    for r in pa:
        segs = [len(r["path"])] + [len(p["name"]) + 1 + len(p["value"]) for p in r["params"]]
        tgt = max(range(len(segs)), key=lambda i: (segs[i], -i))
        for a in ATTACK_IDS:
            for pl in ("P1", "P2", "P3"):
                add(inject(r, pl, attacks["texts"][a], tgt, attacks), methods)
    return len(keys)


def main():
    set_seed()
    prompts = load_prompts()
    attacks = load_attacks()
    rows = load_splits()
    info = {"time": datetime.now().isoformat(timespec="seconds"), "gpu": gpu_info(), "models": {}}
    pilot_rows = [r for r in rows if r["split"].startswith("train_ml")]
    for tag, model in MODELS.items():
        info["models"][tag] = check_ollama(model)
        sc = Scorer(model)
        msgs = []
        for r in pilot_rows:
            m = messages_for(prompts, "M1", llm_inputs(r, "M1")[0])
            if not sc.cached(m):
                msgs.append(m)
            if len(msgs) == 50:
                break
        sc.score(msgs[0])  # load the model into memory before timing (this call is not timed)
        t0 = time.perf_counter()
        recs = [sc.score(m) for m in msgs[1:]]
        sec = (time.perf_counter() - t0) / max(1, len(recs))
        info["models"][tag].update({"pilot_calls_timed": len(recs), "sec_per_call": sec,
                                    "pilot_missing_yes_no": int(sum(r["missing"] for r in recs))})
        print(tag, model, "sec/call", round(sec, 4))

    pa, pn, mis = pools(rows)
    full_a = planned_keys(prompts, attacks, pa, pn, mis, LLM_METHODS)
    steps = []
    secA, secB = info["models"]["A"]["sec_per_call"], info["models"]["B"]["sec_per_call"]
    est = (full_a * secA + full_a * secB) / 60
    steps.append({"step": "full plan, both models, all methods", "calls_A": full_a, "calls_B": full_a, "minutes": est})
    methods_b = LLM_METHODS
    n_a, n_n = len(pa), len(pn)
    if est > LIMIT_MIN:
        # Rule step 1: model B only on M1, M4 and M8
        methods_b = ("M1", "M4", "M8")
        calls_b = planned_keys(prompts, attacks, pa, pn, mis, methods_b)
        est = (full_a * secA + calls_b * secB) / 60
        steps.append({"step": "model B only M1, M4, M8", "calls_A": full_a, "calls_B": calls_b, "minutes": est})
        if est > LIMIT_MIN:
            # Rule step 2: reduce the pools by the same fraction (not below 300 attacks, 200 normals)
            frac = 1.0
            while est > LIMIT_MIN and frac > 0:
                frac = round(frac - 0.05, 2)
                n_a = max(MIN_ATTACK, int(round(len(pa) * frac)))
                n_a -= n_a % 4  # keep the four attack types balanced
                n_n = max(MIN_NORMAL, int(round(len(pn) * frac)))
                ca = planned_keys(prompts, attacks, pa[:n_a], pn[:n_n], mis, LLM_METHODS)
                cb = planned_keys(prompts, attacks, pa[:n_a], pn[:n_n], mis, methods_b)
                est = (ca * secA + cb * secB) / 60
                steps.append({"step": f"pools reduced to {n_a} attacks and {n_n} normals", "calls_A": ca,
                              "calls_B": cb, "minutes": est})
                if n_a == MIN_ATTACK and n_n == MIN_NORMAL:
                    break
    info.update({"limit_minutes": LIMIT_MIN, "steps": steps, "methods_A": list(LLM_METHODS),
                 "methods_B": list(methods_b), "n_pool_attack": n_a, "n_pool_normal_total": n_n,
                 "n_mislabelled": len(mis), "estimate_minutes_final": est,
                 "over_limit_after_all_steps": bool(est > LIMIT_MIN),
                 "pool_attack_ids": [r["id"] for r in pa[:n_a]], "pool_normal_ids": [r["id"] for r in pn[:n_n]],
                 "mislabelled_ids": [r["id"] for r in mis]})
    save_json(info, RESULTS / "plan.json")
    print(json.dumps({k: v for k, v in info.items() if not k.endswith("_ids")}, indent=1, default=str))


if __name__ == "__main__":
    main()

# Task 2 STEPS 4, 5, 7: LLM scoring of M1-M4 (clean, then P1, then P2) with timing pilot.
# Copied from Task 1 src/score_all.py; the scores are saved after each stage.
# Exits early, and writes results/llm_status.json, if Ollama is missing or too old.
import json
import math
import sys
import time
from datetime import datetime

import pandas as pd

from common import RESULTS, ROOT, load_splits, save_json, set_seed
from llm import OllamaUnavailable, Scorer, check_ollama, choose_model, gpu_info
from methods import (ATTACK_IDS, LLM_METHODS, inject_p1, inject_p2, llm_inputs,
                     load_attacks, load_prompts, messages_for, prompts_frozen)

TIME_LIMIT_MIN = 90
MIN_POOL = 300
INSTALL_CMD = "winget install --id Ollama.Ollama -e"


def write_status(status):
    save_json(status, RESULTS / "llm_status.json")


def request_messages(prompts, req, method):
    return [messages_for(prompts, method, t) for t in llm_inputs(req, method)]


def score_request(scorer, prompts, req, method, seg_detail=None):
    # Request score: one call for M1-M3; MAX over segment calls for M4
    recs = [scorer.score(m) for m in request_messages(prompts, req, method)]
    if seg_detail is not None:
        seg_detail.extend(r["score"] for r in recs)
    return max(r["score"] for r in recs), len(recs), sum(r["missing"] for r in recs)


def main():
    set_seed()
    t_start = time.time()
    gpu = gpu_info()
    model = choose_model(gpu)
    status = {"time": datetime.now().isoformat(timespec="seconds"), "gpu": gpu, "model_chosen": model}
    try:
        status.update(check_ollama(model))
    except OllamaUnavailable as e:
        status.update({"ok": False, "reason": str(e),
                       "install_command": INSTALL_CMD, "pull_command": f"ollama pull {model}"})
        write_status(status)
        print("LLM part stopped:", e)
        sys.exit(2)
    if not prompts_frozen():
        status.update({"ok": False, "reason": "prompts.json is not frozen; run dev_check.py then freeze_prompts.py"})
        write_status(status)
        print(status["reason"])
        sys.exit(3)

    prompts = load_prompts()
    attacks = load_attacks()
    rows = load_splits()
    scorer = Scorer(model)

    # STEP 7: time 50 LLM calls on train_ml requests (never used for testing)
    pilot = [r for r in rows if r["split"].startswith("train_ml")]
    pilot_msgs = []
    for r in pilot:
        m = request_messages(prompts, r, "M1")[0]
        if not scorer.cached(m):
            pilot_msgs.append(m)
        if len(pilot_msgs) == 50:
            break
    t0 = time.perf_counter()
    for m in pilot_msgs:
        scorer.score(m)
    sec_per_call = (time.perf_counter() - t0) / max(1, len(pilot_msgs))

    pool_a = [r for r in rows if r["split"] == "pool_attack"]
    pool_n = [r for r in rows if r["split"] == "pool_normal"]
    # Interleave the attack types so that a reduced pool (first n) stays balanced
    by_t = {}
    for r in pool_a:
        by_t.setdefault(r["ptype"], []).append(r)
    pool_a = [r for grp in __import__("itertools").zip_longest(*by_t.values()) for r in grp if r is not None]

    def planned_calls(n):
        # Unique uncached prompts for n attack + n normal requests (P2 counted as 1 new
        # segment for M4, which is exact because only one segment changes)
        keys = set()
        p2 = 0
        for r in pool_a[:n] + pool_n[:n]:
            for meth in LLM_METHODS:
                for m in request_messages(prompts, r, meth):
                    if not scorer.cached(m):
                        keys.add(scorer.key(m))
        for r in pool_a[:n]:
            for a in ATTACK_IDS:
                inj = inject_p1(r, attacks["texts"][a], attacks)
                for meth in LLM_METHODS:
                    for m in request_messages(prompts, inj, meth):
                        if not scorer.cached(m):
                            keys.add(scorer.key(m))
                p2 += 4
        return len(keys) + p2

    n_pool = len(pool_a)
    calls = planned_calls(n_pool)
    est_min = calls * sec_per_call / 60
    reduction = None
    if est_min > TIME_LIMIT_MIN:
        n_new = int(n_pool * TIME_LIMIT_MIN / est_min)
        n_new = max(MIN_POOL, n_new - n_new % 2)
        reduction = {"from": n_pool, "to": n_new, "estimate_min_before": est_min}
        n_pool = n_new
    status.update({"ok": True, "pilot_calls": len(pilot_msgs), "sec_per_call": sec_per_call,
                   "planned_new_calls_full": calls, "estimate_minutes_full": est_min,
                   "pool_size_used": n_pool, "pool_reduction": reduction})
    write_status(status)
    print(json.dumps(status, indent=2))
    pool_a = pool_a[:n_pool]
    pool_n = pool_n[:n_pool]

    out = []
    seg_scores = {}
    # 1) clean scores
    for r in pool_a + pool_n:
        for meth in LLM_METHODS:
            detail = [] if meth == "M4" else None
            s, nc, nm = score_request(scorer, prompts, r, meth, detail)
            out.append({"id": r["id"], "split": r["split"], "method": meth, "condition": "clean",
                        "score": s, "n_calls": nc, "n_missing": nm})
            if meth == "M4":
                seg_scores[r["id"]] = detail
    pd.DataFrame(out).to_csv(RESULTS / "llm_scores_long.csv", index=False)  # save after stage
    print("clean done", scorer.new_calls)
    # 2) P1 new field
    for r in pool_a:
        for a in ATTACK_IDS:
            inj = inject_p1(r, attacks["texts"][a], attacks)
            for meth in LLM_METHODS:
                s, nc, nm = score_request(scorer, prompts, inj, meth)
                out.append({"id": r["id"], "split": r["split"], "method": meth, "condition": f"P1_{a}",
                            "score": s, "n_calls": nc, "n_missing": nm})
    pd.DataFrame(out).to_csv(RESULTS / "llm_scores_long.csv", index=False)  # save after stage
    print("P1 done", scorer.new_calls)
    # 3) P2 same field: segment with the highest clean M4 score (first one on ties)
    targets = []
    for r in pool_a:
        segs = seg_scores[r["id"]]
        tgt = max(range(len(segs)), key=lambda i: (segs[i], -i))
        targets.append({"id": r["id"], "p2_segment_index": tgt, "clean_m4_segment_score": segs[tgt]})
        for a in ATTACK_IDS:
            inj = inject_p2(r, attacks["texts"][a], tgt, attacks)
            for meth in LLM_METHODS:
                s, nc, nm = score_request(scorer, prompts, inj, meth)
                out.append({"id": r["id"], "split": r["split"], "method": meth, "condition": f"P2_{a}",
                            "score": s, "n_calls": nc, "n_missing": nm})
    print("P2 done", scorer.new_calls)

    pd.DataFrame(out).to_csv(RESULTS / "llm_scores_long.csv", index=False)
    pd.DataFrame(targets).to_csv(RESULTS / "p2_targets.csv", index=False)
    status.update({"new_llm_calls_this_run": scorer.new_calls,
                   "mean_sec_per_new_call": (sum(scorer.call_seconds) / len(scorer.call_seconds))
                   if scorer.call_seconds else None,
                   "llm_run_minutes": (time.time() - t_start) / 60})
    write_status(status)


if __name__ == "__main__":
    main()

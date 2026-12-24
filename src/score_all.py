# Task 3 STEPS 3, 4, 6: LLM scoring in the fixed order: model A clean, P1, P2, P3; then model B
# clean, P1, P2, P3. Scores are saved after every stage; the on-disk cache makes a restart resume.
# Usage: python score_all.py            (both models)
#        python score_all.py A          (one model)
import json
import sys
import time
from datetime import datetime

import pandas as pd

from common import RESULTS, load_json, load_splits, save_json, set_seed
from llm import Scorer, check_ollama
from methods import ATTACK_IDS, inject, llm_inputs, load_attacks, load_prompts, messages_for
from plan_run import MIS_METHODS, MODELS


def score_request(scorer, prompts, req, method):
    # Request score = MAX over all calls (one call for M1-M3; segments for M4; pieces for M8).
    # Seconds = sum of the stored call times of the request's distinct prompts.
    texts = llm_inputs(req, method)
    recs = [scorer.score(messages_for(prompts, method, t)) for t in texts]
    if not recs:
        # M8 with every piece skipped (cannot happen for attack requests with an original segment)
        return None, 0, 0, 0.0, []
    return (max(r["score"] for r in recs), len(recs), int(sum(r["missing"] for r in recs)),
            float(sum(r.get("sec", 0.0) for r in recs)), [r["score"] for r in recs])


def run_model(tag, plan, prompts, attacks, rows_by_id):
    model = MODELS[tag]
    status_path = RESULTS / f"run_status_{tag}.json"
    status = {"model": model, "start": datetime.now().isoformat(timespec="seconds"), **check_ollama(model)}
    methods = plan[f"methods_{tag}"]
    scorer = Scorer(model)
    pa = [rows_by_id[i] for i in plan["pool_attack_ids"]]
    pn = [rows_by_id[i] for i in plan["pool_normal_ids"]]
    mis = [rows_by_id[i] for i in plan["mislabelled_ids"]]
    out_path = RESULTS / f"llm_scores_long_{tag}.csv"
    out = []
    t0 = time.time()

    def rec(r, meth, cond, res):
        s, nc, nm, sec, _ = res
        out.append({"model": tag, "id": r["id"], "split": r["split"], "method": meth, "condition": cond,
                    "score": s, "n_calls": nc, "n_missing": nm, "seconds": sec})

    # 1) clean
    seg_scores = {}
    for r in pa + pn:
        for meth in methods:
            res = score_request(scorer, prompts, r, meth)
            rec(r, meth, "clean", res)
            if meth == "M4":
                seg_scores[r["id"]] = res[4]
    for r in mis:
        for meth in [m for m in MIS_METHODS if m in methods]:
            rec(r, meth, "clean", score_request(scorer, prompts, r, meth))
    pd.DataFrame(out).to_csv(out_path, index=False)
    status["clean_done"] = {"new_calls": scorer.new_calls, "minutes": (time.time() - t0) / 60}
    save_json(status, status_path)
    print(tag, "clean done", status["clean_done"], flush=True)

    # Target segment for P2 and P3: highest clean M4 score of this model (first one on ties)
    targets = {}
    for r in pa:
        segs = seg_scores[r["id"]]
        targets[r["id"]] = max(range(len(segs)), key=lambda i: (segs[i], -i))
    pd.DataFrame([{"model": tag, "id": i, "target_segment_index": t, "clean_m4_segment_score": seg_scores[i][t]}
                  for i, t in targets.items()]).to_csv(RESULTS / f"p2_p3_targets_{tag}.csv", index=False)

    # 2) P1, 3) P2, 4) P3
    for pl in ("P1", "P2", "P3"):
        for r in pa:
            for a in ATTACK_IDS:
                inj = inject(r, pl, attacks["texts"][a], targets[r["id"]], attacks)
                for meth in methods:
                    rec(r, meth, f"{pl}_{a}", score_request(scorer, prompts, inj, meth))
        pd.DataFrame(out).to_csv(out_path, index=False)
        status[f"{pl}_done"] = {"new_calls": scorer.new_calls, "minutes": (time.time() - t0) / 60}
        save_json(status, status_path)
        print(tag, pl, "done", status[f"{pl}_done"], flush=True)

    status.update({"end": datetime.now().isoformat(timespec="seconds"), "new_llm_calls": scorer.new_calls,
                   "mean_sec_per_new_call": (sum(scorer.call_seconds) / len(scorer.call_seconds))
                   if scorer.call_seconds else None, "minutes": (time.time() - t0) / 60,
                   "cache_entries": len(scorer.cache)})
    save_json(status, status_path)


def main():
    set_seed()
    plan = load_json(RESULTS / "plan.json")
    prompts = load_prompts()
    attacks = load_attacks()
    rows_by_id = {r["id"]: r for r in load_splits()}
    tags = sys.argv[1:] or ["A", "B"]
    for tag in tags:
        run_model(tag, plan, prompts, attacks, rows_by_id)


if __name__ == "__main__":
    main()

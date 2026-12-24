# Task 3 STEP 1, stage 2: build the sets (seed 43) with the frozen normal rule, and write the
# ordered queue of pool_normal candidates for the manual reading (no scores exist at this point).
import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd

from common import DATA, FIX_CSV, NORMAL_COL, SEED, save_json, set_seed
from normal_rule import is_payload, rule_hits

TYPES = ("SQLi", "OSCmd", "PathTrav", "CodeInj")


def main():
    set_seed()
    lock = open(DATA / "normal_rule.lock").read().strip()
    assert hashlib.sha256(open(DATA / "normal_rule.json", "rb").read()).hexdigest() == lock, "rule changed"
    fix = pd.read_csv(FIX_CSV, dtype=str, keep_default_na=False, usecols=[NORMAL_COL])[NORMAL_COL].to_numpy() == "1"
    rows = [json.loads(l) for l in open(DATA / "candidates.jsonl", encoding="utf-8")]
    rng = np.random.default_rng(SEED)
    for r in rows:
        if r["label"] == 0:
            r["rule_hits"] = rule_hits(r)
            r["fix_normal_row"] = bool(fix[r["row"]])
    info = {}
    out = []

    # Attacks: 250 per type for train_ml, 150 per type for pool_attack
    attacks = [r for r in rows if r["label"] == 1]
    for t in TYPES:
        lst = [attacks[k] for k in rng.permutation(len(attacks)) if attacks[k]["ptype"] == t]
        out += [dict(r, set="train_ml_attack") for r in lst[:250]]
        out += [dict(r, set="pool_attack") for r in lst[250:400]]

    normals = [r for r in rows if r["label"] == 0]
    # Clean train normals: train side, rule passes, fix label normal (use what exists)
    tr = [r for r in normals if r["side"] == "train_side"]
    clean_tr = [tr[k] for k in rng.permutation(len(tr)) if not tr[k]["rule_hits"] and tr[k]["fix_normal_row"]]
    out += [dict(r, set="train_ml_normal_clean") for r in clean_tr[:1000]]
    used = {r["key"] for r in clean_tr[:1000]}
    # Raw normals for M5_raw: original labels only, no cleaning, train side, not in any other set
    raw = [tr[k] for k in rng.permutation(len(tr)) if tr[k]["key"] not in used]
    out += [dict(r, set="train_ml_normal_raw") for r in raw[:1000]]

    # Pool side: mislabelled test (payload by the fixed rule) and the pool_normal queue
    ps = [r for r in normals if r["side"] == "pool_side"]
    perm = rng.permutation(len(ps))
    mis = [ps[k] for k in perm if is_payload(ps[k]["rule_hits"])]
    out += [dict(r, set="mislabelled") for r in mis[:300]]
    prio_a = [ps[k] for k in perm if not ps[k]["rule_hits"] and ps[k]["fix_normal_row"]]
    prio_b = [ps[k] for k in perm if not ps[k]["rule_hits"] and not ps[k]["fix_normal_row"]]
    queue = [dict(r, priority="A_fix_and_rule") for r in prio_a] + [dict(r, priority="B_rule_only") for r in prio_b]
    for i, r in enumerate(queue):
        r["qid"] = f"q{i:04d}"
    with open(DATA / "pool_normal_queue.jsonl", "w", encoding="utf-8") as f:
        for r in queue:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(DATA / "sets_stage2.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    keys = [r["key"] for r in out] + [r["key"] for r in queue]
    assert len(keys) == len(set(keys)), "near duplicate across sets"
    info["sets"] = dict(Counter(r["set"] for r in out))
    info["pool_attack_by_type"] = dict(Counter(r["ptype"] for r in out if r["set"] == "pool_attack"))
    info["queue"] = {"A_fix_and_rule": len(prio_a), "B_rule_only": len(prio_b)}
    info["train_side_rule_and_fix"] = len(clean_tr)
    info["pool_side_payload_candidates"] = len(mis)
    save_json(info, DATA / "stage2_info.json")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

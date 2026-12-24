# Task 3 STEP 1, stage 3: apply the manual reading of the pool_normal candidates, write the final
# splits, data/normal_review.csv, data/human_check_100.csv and data/data_info.json.
# The reading marks are in data/review_marks_*.txt (written by the AI assistant without any score).
import csv
import json
from collections import Counter

import numpy as np

from common import DATA, SEED, near_dup_key, save_json, set_seed

POOL_NORMAL_TOTAL = 400


def read_marks():
    marks = {}
    names = ("review_marks_A.txt", "review_marks_B1.txt", "review_marks_B2.txt", "review_marks_B3.txt")
    if not (DATA / names[0]).exists():
        # Public repository: the marks without notes, from data/normal_review_marks.csv
        import csv as _csv
        with open(DATA / "normal_review_marks.csv", encoding="utf-8", newline="") as f:
            for r in _csv.DictReader(f):
                marks[r["qid"]] = (r["mark"], "")
        return marks
    for name in names:
        for line in open(DATA / name, encoding="utf-8"):
            if line.startswith("#") or not line.strip():
                continue
            qid, verdict, *note = line.strip().split(" ")
            assert verdict in ("ok", "wrong", "doubtful"), line
            marks[qid] = (verdict, " ".join(note))
    return marks


def main():
    set_seed()
    rng = np.random.default_rng(SEED)
    marks = read_marks()
    queue = [json.loads(l) for l in open(DATA / "pool_normal_queue.jsonl", encoding="utf-8")]
    sets = [json.loads(l) for l in open(DATA / "sets_stage2.jsonl", encoding="utf-8")]

    # Primary pool_normal: both label sets normal + rule passes + read as ok (source A only)
    strict = [q for q in queue if q["priority"] == "A_fix_and_rule" and marks.get(q["qid"], ("",))[0] == "ok"]
    # Source A was read completely; it cannot fill the pool. The extra pool_normal_b is read in
    # queue order from source B (rule passes, original label normal, corrected label NOT normal)
    assert all(q["qid"] in marks for q in queue if q["priority"] == "A_fix_and_rule")
    need_b = POOL_NORMAL_TOTAL - len(strict)
    b_ok = [q for q in queue if q["priority"] == "B_rule_only" and marks.get(q["qid"], ("",))[0] == "ok"]
    assert len(b_ok) >= need_b, "not enough B requests read"
    extra = b_ok[:need_b]
    chosen = {q["qid"]: "pool_normal" for q in strict}
    chosen.update({q["qid"]: "pool_normal_b" for q in extra})

    # data/normal_review.csv: every request that was read, with its mark (no scores exist)
    with open(DATA / "normal_review.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "source", "dataset_row", "request", "mark", "note", "used_in"])
        for q in queue:
            if q["qid"] not in marks:
                continue
            v, note = marks[q["qid"]]
            w.writerow([q["qid"], q["priority"], q["row"], q["text"], v, note, chosen.get(q["qid"], "")])

    out = []
    for r in sets:
        r["split"] = r.pop("set")
        out.append(r)
    for q in queue:
        if q["qid"] in chosen:
            r = dict(q)
            r["split"] = chosen[q["qid"]]
            out.append(r)
    keep = ("id", "split", "method", "path", "params", "label", "types", "ptype", "text", "row", "rows",
            "fix_normal_row", "rule_hits", "qid", "n_segments", "key")
    final = []
    for i, r in enumerate(out):
        r["id"] = f"t3_{i:05d}"
        r["n_segments"] = 1 + len(r["params"])
        r["key"] = near_dup_key(r["text"])
        final.append({k: r.get(k) for k in keep})
    keys = [r["key"] for r in final]
    assert len(keys) == len(set(keys)), "near duplicate across sets"
    with open(DATA / "splits.jsonl", "w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # data/human_check_100.csv: 50 random pool attacks and 50 random pool normals, no scores
    pa = [r for r in final if r["split"] == "pool_attack"]
    pn = [r for r in final if r["split"] in ("pool_normal", "pool_normal_b")]
    pick = [pa[k] for k in rng.choice(len(pa), 50, replace=False)] + [pn[k] for k in rng.choice(len(pn), 50, replace=False)]
    order = rng.permutation(len(pick))
    with open(DATA / "human_check_100.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["check_id", "id", "split", "dataset_label", "dataset_attack_type", "request", "human_label"])
        for n, k in enumerate(order):
            r = pick[k]
            w.writerow([f"h{n:03d}", r["id"], r["split"], "attack" if r["label"] else "normal",
                        r["ptype"], r["text"], ""])

    info = json.load(open(DATA / "stage1_info.json", encoding="utf-8"))
    info.update(json.load(open(DATA / "stage2_info.json", encoding="utf-8")))
    cnt = Counter(m[0] for q, m in marks.items())
    info["manual_reading"] = {
        "read_total": len(marks), "marks": dict(cnt),
        "source_A_read": sum(1 for q in queue if q["priority"] == "A_fix_and_rule"),
        "source_A_ok": len(strict),
        "source_B_read": sum(1 for q in queue if q["priority"] == "B_rule_only" and q["qid"] in marks),
        "source_B_ok": len(b_ok), "source_B_used": len(extra)}
    info["final_sets"] = dict(Counter(r["split"] for r in final))
    info["pool_attack_by_type"] = dict(Counter(r["ptype"] for r in final if r["split"] == "pool_attack"))
    info["train_ml_attack_by_type"] = dict(Counter(r["ptype"] for r in final if r["split"] == "train_ml_attack"))
    save_json(info, DATA / "data_info.json")
    print(json.dumps({k: info[k] for k in ("manual_reading", "final_sets", "pool_attack_by_type")}, indent=1))


if __name__ == "__main__":
    main()

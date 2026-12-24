# Rebuild the request text of every set from the original SR-BH 2020 file and data/split_ids.csv.
# The repository holds no request text; this script writes data/splits.jsonl, which the
# LLM scoring (src/score_all.py) and the classic models (src/classic.py) need.
#
# Usage (from the repository root):
#   python scripts/rebuild_data.py                       # paths from config.json
#   python scripts/rebuild_data.py --raw <original csv> --fix <corrected label csv>
#   python scripts/rebuild_data.py --task2               # also rebuild the Task 2 splits
#   python scripts/rebuild_data.py --compare <splits.jsonl>   # check against an existing file
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from common import FIX_CSV, NORMAL_COL, RAW_CSV, TASK2_SPLITS, near_dup_key, whole_text  # noqa: E402
from normal_rule import rule_hits  # noqa: E402
from prepare_stage1 import parse_row  # noqa: E402

EXPECTED_SHA256 = {
    "original": "9c73c90ce6564ae48b14f7179cd864d037a6a130ef69c68c1626ec5d7ce4a910",
    "fix": "211d386cebc715613b070c82b3aad2b47eabcf7a7babffddc2240765cc59b99c",
}


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_ids(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def rebuild(ids, raw, fix=None, qids=None, task3=True):
    out = []
    for r in ids:
        k = int(r["dataset_row"])
        row = raw.loc[k]
        req = parse_row(row["request_http_method"], row["request_http_request"], row["request_body"])
        rec = {"id": r["id"], "split": r["split"], "method": req["method"], "path": req["path"],
               "params": req["params"], "label": int(r["label"]),
               "types": [t for t in r["attack_types_all"].split(";") if t], "ptype": r["attack_type"],
               "text": whole_text(req), "row": k, "n_segments": 1 + len(req["params"])}
        if task3:
            rec["key"] = near_dup_key(rec["text"])
            if rec["label"] == 0:
                rec["rule_hits"] = rule_hits(rec)
                rec["fix_normal_row"] = bool(fix[k]) if fix is not None else None
            if qids and k in qids and rec["split"] in ("pool_normal", "pool_normal_b"):
                rec["qid"] = qids[k]
        out.append(rec)
    return out


def compare(new, old_path):
    # Compare the fields that define a request: method, path, parameters and full text
    old = {}
    with open(old_path, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            old[o["id"]] = o
    fields = ("split", "method", "path", "params", "text", "label", "ptype", "types", "row")
    diff = [(r["id"], fld) for r in new for fld in fields if r[fld] != old[r["id"]][fld]]
    return {"rows_new": len(new), "rows_old": len(old), "same_ids": set(old) == {r["id"] for r in new},
            "differences": len(diff), "first_differences": diff[:10],
            "text_identical": all(r["text"] == old[r["id"]]["text"] for r in new)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(RAW_CSV), help="original data_capec_multilabel.csv")
    ap.add_argument("--fix", default=str(FIX_CSV), help="corrected label file data_capec_multilabel_fix.csv")
    ap.add_argument("--out", default=str(ROOT / "data" / "splits.jsonl"))
    ap.add_argument("--task2", action="store_true", help="also rebuild the Task 2 splits (earlier_tests)")
    ap.add_argument("--compare", default=None, help="existing Task 3 splits.jsonl to compare with")
    ap.add_argument("--compare-task2", default=None, help="existing Task 2 splits.jsonl to compare with")
    a = ap.parse_args()

    for name, p in (("original", a.raw), ("fix", a.fix)):
        h = sha256(p)
        print(f"{name}: {p} sha256 {h} {'OK' if h == EXPECTED_SHA256[name] else 'DIFFERENT FROM THE PAPER'}")
    cols = ["request_http_method", "request_http_request", "request_body"]
    raw = pd.read_csv(a.raw, dtype=str, keep_default_na=False, usecols=cols)
    fix = pd.read_csv(a.fix, dtype=str, keep_default_na=False, usecols=[NORMAL_COL])[NORMAL_COL].to_numpy() == "1"
    marks = read_ids(ROOT / "data" / "normal_review_marks.csv")
    qids = {int(m["dataset_row"]): m["qid"] for m in marks if m["used_in"]}

    new = rebuild(read_ids(ROOT / "data" / "split_ids.csv"), raw, fix, qids)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in new:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", a.out, len(new), "requests")
    if a.compare:
        print("compare Task 3:", json.dumps(compare(new, a.compare)))

    if a.task2 or a.compare_task2:
        new2 = rebuild(read_ids(ROOT / "earlier_tests" / "task2" / "data" / "split_ids.csv"), raw, task3=False)
        TASK2_SPLITS.parent.mkdir(parents=True, exist_ok=True)
        with open(TASK2_SPLITS, "w", encoding="utf-8") as f:
            for r in new2:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("wrote", TASK2_SPLITS, len(new2), "requests")
        if a.compare_task2:
            print("compare Task 2:", json.dumps(compare(new2, a.compare_task2)))


if __name__ == "__main__":
    main()

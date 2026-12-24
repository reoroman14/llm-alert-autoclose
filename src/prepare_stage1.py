# Task 3 STEP 1, stage 1: same filters, decoding and duplicate rules as Task 2; then remove every
# request of any Task 2 split and every near duplicate of one; attach the corrected (fix) label;
# split the remaining normal requests at random (seed 43) into a train side and a pool side.
# The exclusion rule for the normal class is written later from train-side rows only.
import json
import re
from collections import Counter, defaultdict
from urllib.parse import unquote, unquote_plus

import numpy as np
import pandas as pd

from common import (ATTACK_TYPES, DATA, FIX_CSV, MAX_VALUE_LEN, NORMAL_COL, RAW_CSV, SEED, TASK2_SPLITS,
                    near_dup_key, save_json, set_seed, sha256_file, whole_text)

FORM_RE = re.compile(r"^[^=&\s]+=[^&]*(&[^=&]*=?[^&]*)*$")
stats = Counter()


# Parsing copied from Task 2 src/prepare_data.py (unchanged behaviour)
def decode(s, plus=True):
    return unquote_plus(s, encoding="utf-8", errors="replace") if plus else unquote(s, encoding="utf-8", errors="replace")


def cut(v):
    if len(v) > MAX_VALUE_LEN:
        stats["values_cut"] += 1
        return v[:MAX_VALUE_LEN]
    return v


def parse_pairs(raw, source):
    out = []
    for part in raw.split("&"):
        if part == "":
            continue
        name, _, value = part.partition("=")
        out.append({"source": source, "name": decode(name), "value": cut(decode(value))})
    return out


def parse_row(method, uri, body):
    path_raw, _, query = uri.partition("?")
    params = parse_pairs(query, "query")
    if body != "":
        if FORM_RE.match(body):
            params += parse_pairs(body, "body")
        else:
            stats["non_form_bodies"] += 1
            params.append({"source": "body", "name": "body", "value": cut(decode(body))})
    return {"method": method, "path": decode(path_raw, plus=False), "params": params}


def main():
    set_seed()
    df = pd.read_csv(RAW_CSV, dtype=str, keep_default_na=False, low_memory=False)
    fix = pd.read_csv(FIX_CSV, dtype=str, keep_default_na=False, low_memory=False, usecols=[NORMAL_COL])
    assert len(fix) == len(df)
    labels = df[[NORMAL_COL] + [c for c in df.columns if c[:1].isdigit() and c != NORMAL_COL]].astype(int)
    fix_normal = fix[NORMAL_COL].astype(int).to_numpy() == 1
    attack_cols = [c for c in labels.columns if c != NORMAL_COL]
    any_attack = labels[attack_cols].sum(axis=1) > 0
    four = list(ATTACK_TYPES)
    is_attack = (labels[four].sum(axis=1) > 0) & (labels[NORMAL_COL] == 0)
    is_normal = (labels[NORMAL_COL] == 1) & ~any_attack
    info = {"fix_file": {"sha256": sha256_file(FIX_CSV), "rows": len(fix),
                         "normal_original": int((labels[NORMAL_COL] == 1).sum()),
                         "normal_fix": int(fix_normal.sum()),
                         "original_normal_but_fix_not_normal": int(((labels[NORMAL_COL] == 1).to_numpy() & ~fix_normal).sum())}}

    recs = []
    sel = df[is_attack | is_normal]
    lab_sel = labels.loc[sel.index]
    for idx, method, uri, body in zip(sel.index, sel["request_http_method"], sel["request_http_request"], sel["request_body"]):
        req = parse_row(method, uri, body)
        if len(req["params"]) == 0:
            continue
        lab = 0 if lab_sel.at[idx, NORMAL_COL] == 1 else 1
        types = [ATTACK_TYPES[c] for c in four if lab_sel.at[idx, c] == 1] if lab else []
        req.update({"row": int(idx), "rows": [int(idx)], "label": lab, "types": types, "text": whole_text(req)})
        recs.append(req)

    # Same duplicate rules as Task 2 (exact, then near; groups with both labels dropped).
    # The rows of each group are kept so that the fix label can be checked for all of them.
    def dedup(items, keyf, name):
        groups = defaultdict(list)
        for r in items:
            groups[keyf(r)].append(r)
        kept, conflict = [], 0
        for g in groups.values():
            if len({r["label"] for r in g}) > 1:
                conflict += 1
                continue
            rep = g[0]
            rep["rows"] = sorted({x for r in g for x in r["rows"]})
            kept.append(rep)
        info[name] = {"before": len(items), "after": len(kept), "groups_with_both_labels_dropped": conflict}
        return kept

    recs = dedup(recs, lambda r: r["text"], "exact_dedup")
    recs = dedup(recs, lambda r: near_dup_key(r["text"]), "near_dedup")
    info["after_dedup"] = {"attack": sum(r["label"] == 1 for r in recs), "normal": sum(r["label"] == 0 for r in recs)}

    # Remove every request of a Task 2 split and every near duplicate of one
    t2keys = set()
    with open(TASK2_SPLITS, encoding="utf-8") as f:
        for line in f:
            t2keys.add(near_dup_key(json.loads(line)["text"]))
    before = len(recs)
    recs = [r for r in recs if near_dup_key(r["text"]) not in t2keys]
    info["removed_task2_split_or_near_duplicate"] = before - len(recs)
    info["task2_split_rows"] = len(t2keys)

    # Primary attack type exactly as in Task 2 (rarest label first, Task 2 order)
    # Task 2 order of the primary type (rarest label first), from Task 2 data_info.json
    rarity = ["CodeInj", "PathTrav", "OSCmd", "SQLi"]
    for r in recs:
        r["ptype"] = min(r["types"], key=rarity.index) if r["label"] == 1 else "normal"
        # Corrected label: normal only if every row of its duplicate group is normal in the fix file
        r["fix_normal"] = bool(all(fix_normal[x] for x in r["rows"])) if r["label"] == 0 else False
    info["remaining"] = {"attack": sum(r["label"] == 1 for r in recs), "normal": sum(r["label"] == 0 for r in recs),
                         "normal_and_fix_normal": sum(r["label"] == 0 and r["fix_normal"] for r in recs),
                         "attack_by_primary_type": dict(Counter(r["ptype"] for r in recs if r["label"] == 1))}

    # Random sides for normal requests (seed 43): rules are written from the train side only
    rng = np.random.default_rng(SEED)
    normals = [r for r in recs if r["label"] == 0]
    order = rng.permutation(len(normals))
    half = len(normals) // 2
    for pos, k in enumerate(order):
        normals[k]["side"] = "train_side" if pos < half else "pool_side"
    for r in recs:
        r.setdefault("side", "attack")
        r["key"] = near_dup_key(r["text"])
    with open(DATA / "candidates.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    info["values_cut_at_1500"] = stats["values_cut"]
    info["non_form_bodies_as_one_param"] = stats["non_form_bodies"]
    info["normal_sides"] = dict(Counter(r["side"] for r in normals))
    save_json(info, DATA / "stage1_info.json")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

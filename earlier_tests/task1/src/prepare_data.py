# STEP 2: parse CSIC 2010, drop constant headers and cookies, remove duplicates,
# then build disjoint splits (train_ml, pool_attack, pool_normal, dev).
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from common import (DATA, DATA_RAW, DROP_HEADERS_ALWAYS, RAW_FILES, ROOT, SEED,
                    TABLES, read_raw_requests, parse_request, save_json,
                    segments_of, set_seed, sha256_file, whole_text)

SPLIT_SIZES = {
    # name: (label, size)
    "dev_attack": (1, 50),
    "dev_normal": (0, 50),
    "train_ml_attack": (1, 1000),
    "train_ml_normal": (0, 1000),
    "pool_attack": (1, 600),
    "pool_normal": (0, 600),
}


def main():
    set_seed()
    info = {"files": {}}
    parsed = []
    for fname, label in RAW_FILES.items():
        path = DATA_RAW / fname
        raws = read_raw_requests(path)
        info["files"][fname] = {"sha256": sha256_file(path), "n_requests": len(raws), "label": label}
        for j, r in enumerate(raws):
            req = parse_request(r)
            req["label"] = label
            req["source_file"] = fname
            req["source_index"] = j
            parsed.append(req)

    # Find headers that are constant over the whole dataset (absence counts as a value)
    names = set()
    for req in parsed:
        names.update(req["headers"].keys())
    values = defaultdict(set)
    for req in parsed:
        for nm in names:
            values[nm].add(req["headers"].get(nm, "<absent>"))
    constant = sorted(nm for nm in names if len(values[nm]) == 1)
    kept = sorted(nm for nm in names if nm not in constant and nm not in DROP_HEADERS_ALWAYS)
    info["headers_constant_dropped"] = constant
    info["headers_dropped_cookie_or_body_framing"] = sorted(set(DROP_HEADERS_ALWAYS) & names)
    info["headers_kept"] = {nm: sorted(values[nm]) for nm in kept}

    for req in parsed:
        req["kept_headers"] = [(nm.capitalize(), req["headers"][nm]) for nm in kept if nm in req["headers"]]
        del req["headers"]
        req["text"] = whole_text(req)

    # Remove duplicates BEFORE any split. Duplicate = same parsed request text.
    by_text = defaultdict(list)
    for k, req in enumerate(parsed):
        by_text[req["text"]].append(k)
    n_conflict_texts = 0
    n_conflict_rows = 0
    unique = []
    for text, idx in by_text.items():
        labels = {parsed[k]["label"] for k in idx}
        if len(labels) > 1:
            # Same text with both labels: drop all copies (cannot keep one official label)
            n_conflict_texts += 1
            n_conflict_rows += len(idx)
            continue
        unique.append(parsed[idx[0]])
    counts_before = {lab: sum(1 for r in parsed if r["label"] == lab) for lab in (0, 1)}
    counts_after = {lab: sum(1 for r in unique if r["label"] == lab) for lab in (0, 1)}
    info["dedup"] = {
        "before": {"normal": counts_before[0], "attack": counts_before[1]},
        "after": {"normal": counts_after[0], "attack": counts_after[1]},
        "texts_with_both_labels_dropped": n_conflict_texts,
        "rows_with_both_labels_dropped": n_conflict_rows,
    }

    # Disjoint random splits with seed 42
    rng = np.random.default_rng(SEED)
    pools = {lab: [r for r in unique if r["label"] == lab] for lab in (0, 1)}
    order = {lab: rng.permutation(len(pools[lab])) for lab in (0, 1)}
    pos = {0: 0, 1: 0}
    rows = []
    for split, (lab, size) in SPLIT_SIZES.items():
        take = order[lab][pos[lab]:pos[lab] + size]
        pos[lab] += size
        for k in take:
            r = dict(pools[lab][k])
            r["split"] = split
            rows.append(r)
    for i, r in enumerate(rows):
        r["id"] = f"{r['split']}_{i:05d}"
        r["n_segments"] = len(segments_of(r))
    with open(DATA / "splits.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len(ids)
    assert len({r["text"] for r in rows}) == len(rows), "splits are not disjoint"

    # 50 random anomalous requests (from all unique anomalous requests) for the manual check
    rng2 = np.random.default_rng(SEED)
    pick = rng2.choice(len(pools[1]), size=50, replace=False)
    with open(DATA / "anomalous_sample50.txt", "w", encoding="utf-8") as f:
        for n, k in enumerate(pick):
            f.write(f"### {n:02d} {pools[1][k]['source_file']}#{pools[1][k]['source_index']}\n")
            f.write(pools[1][k]["text"] + "\n\n")

    # Table 1: data
    t1 = []
    for fname, meta in info["files"].items():
        t1.append({"item": f"raw file {fname}", "label": "normal" if meta["label"] == 0 else "anomalous",
                   "count": meta["n_requests"]})
    t1 += [
        {"item": "unique after dedup", "label": "normal", "count": counts_after[0]},
        {"item": "unique after dedup", "label": "anomalous", "count": counts_after[1]},
        {"item": "texts dropped (both labels)", "label": "both", "count": n_conflict_texts},
    ]
    for split, (lab, size) in SPLIT_SIZES.items():
        sub = [r for r in rows if r["split"] == split]
        t1.append({"item": f"split {split}", "label": "normal" if lab == 0 else "anomalous", "count": len(sub)})
    for split in ("pool_attack", "pool_normal"):
        sub = [r["n_segments"] for r in rows if r["split"] == split]
        t1.append({"item": f"mean segments per request, {split}", "label": "",
                   "count": round(float(np.mean(sub)), 3)})
    df = pd.DataFrame(t1)
    # Print counts as integers and means with 3 decimals
    df["count"] = [str(int(v)) if float(v).is_integer() else f"{v:.3f}" for v in df["count"]]
    df.to_csv(TABLES / "table1_data.csv", index=False)
    with open(TABLES / "table1_data.tex", "w", encoding="utf-8") as f:
        f.write(df.to_latex(index=False, escape=True))
    save_json(info, DATA / "data_info.json")
    print(json.dumps(info, indent=2, ensure_ascii=False)[:4000])
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

# Task 2 STEP 2: SR-BH 2020 -> filtered, de-duplicated, disjoint splits.
# Only method, path and parameters are used (no IP, port, time, cookie, host, referer,
# user agent, other headers or response fields).
import json
import re
from collections import Counter, defaultdict
from urllib.parse import unquote, unquote_plus

import numpy as np
import pandas as pd

from common import (ATTACK_TYPES, DATA, MAX_VALUE_LEN, NORMAL_COL, RAW_CSV, SEED, TABLES,
                    md5_file, near_dup_key, save_json, segments_of, set_seed, sha256_file,
                    whole_text)

PUBLISHED = {"total": 907814, "normal": 525195, "anomalous": 382619}
FORM_RE = re.compile(r"^[^=&\s]+=[^&]*(&[^=&]*=?[^&]*)*$")

# Split sizes per class
SIZES = [("dev", 50), ("train_ml", 1000), ("pool", 600)]

stats = Counter()


def decode(s, plus=True):
    return unquote_plus(s, encoding="utf-8", errors="replace") if plus else unquote(s, encoding="utf-8", errors="replace")


def cut(v):
    # Limit each parameter value to MAX_VALUE_LEN characters and count the cuts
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
            # A body that is not name=value pairs becomes one parameter named "body"
            stats["non_form_bodies"] += 1
            params.append({"source": "body", "name": "body", "value": cut(decode(body))})
    return {"method": method, "path": decode(path_raw, plus=False), "params": params}


def main():
    set_seed()
    df = pd.read_csv(RAW_CSV, dtype=str, keep_default_na=False, low_memory=False)
    labels = df[[NORMAL_COL] + [c for c in df.columns if c[:1].isdigit() and c != NORMAL_COL]].astype(int)
    attack_cols = [c for c in labels.columns if c != NORMAL_COL]
    any_attack = labels[attack_cols].sum(axis=1) > 0
    info = {
        "file": {"sha256": sha256_file(RAW_CSV), "md5": md5_file(RAW_CSV), "rows": len(df),
                 "normal_label_rows": int((labels[NORMAL_COL] == 1).sum()),
                 "anomalous_rows": int((labels[NORMAL_COL] == 0).sum()),
                 "rows_with_any_attack_label": int(any_attack.sum()),
                 "empty_rows": int((df["request_http_method"] == "").sum())},
        "published": PUBLISHED,
        "label_totals": {c: int(labels[c].sum()) for c in labels.columns},
    }
    four = list(ATTACK_TYPES)
    has_four = labels[four].sum(axis=1) > 0
    is_attack = has_four & (labels[NORMAL_COL] == 0)
    is_normal = (labels[NORMAL_COL] == 1) & ~any_attack
    info["selection"] = {"attack_rows_with_one_of_four": int(has_four.sum()),
                         "attack_rows_also_normal_removed": int((has_four & (labels[NORMAL_COL] == 1)).sum()),
                         "attack_rows_kept": int(is_attack.sum()),
                         "normal_rows_kept": int(is_normal.sum())}

    recs = []
    sel = df[is_attack | is_normal]
    lab_sel = labels.loc[sel.index]
    for idx, method, uri, body in zip(sel.index, sel["request_http_method"], sel["request_http_request"],
                                      sel["request_body"]):
        req = parse_row(method, uri, body)
        if len(req["params"]) == 0:
            continue
        lab = 0 if lab_sel.at[idx, NORMAL_COL] == 1 else 1
        types = [ATTACK_TYPES[c] for c in four if lab_sel.at[idx, c] == 1] if lab else []
        req.update({"row": int(idx), "label": lab, "types": types, "text": whole_text(req)})
        recs.append(req)
    info["with_params"] = {"normal": sum(r["label"] == 0 for r in recs), "attack": sum(r["label"] == 1 for r in recs)}
    info["values_cut_at_1500"] = stats["values_cut"]
    info["non_form_bodies_as_one_param"] = stats["non_form_bodies"]

    # Exact duplicates first, then near duplicates; groups with both labels are dropped
    def dedup(items, keyf, name):
        groups = defaultdict(list)
        for r in items:
            groups[keyf(r)].append(r)
        kept, conflict_groups, conflict_rows = [], 0, 0
        for g in groups.values():
            if len({r["label"] for r in g}) > 1:
                conflict_groups += 1
                conflict_rows += len(g)
                continue
            kept.append(g[0])
        info[name] = {"before": len(items), "after": len(kept), "groups_with_both_labels_dropped": conflict_groups,
                      "rows_in_those_groups": conflict_rows,
                      "after_normal": sum(r["label"] == 0 for r in kept),
                      "after_attack": sum(r["label"] == 1 for r in kept)}
        return kept

    recs = dedup(recs, lambda r: r["text"], "exact_dedup")
    recs = dedup(recs, lambda r: near_dup_key(r["text"]), "near_dedup")

    # Primary type for even sampling: the rarest of the request's attack labels
    attacks = [r for r in recs if r["label"] == 1]
    normals = [r for r in recs if r["label"] == 0]
    type_count = Counter(t for r in attacks for t in r["types"])
    rarity = sorted(ATTACK_TYPES.values(), key=lambda t: type_count[t])
    for r in attacks:
        r["ptype"] = min(r["types"], key=rarity.index)
    for r in normals:
        r["ptype"] = "normal"
    info["unique_attacks_by_label"] = dict(type_count)
    info["unique_attacks_by_primary_type"] = dict(Counter(r["ptype"] for r in attacks))
    info["primary_type_priority_rarest_first"] = rarity
    info["multi_type_attacks"] = sum(len(r["types"]) > 1 for r in attacks)

    rng = np.random.default_rng(SEED)
    rows = []
    # Normal requests: one shuffled list
    order = rng.permutation(len(normals))
    pos = 0
    for split, n in SIZES:
        for k in order[pos:pos + n]:
            rows.append(dict(normals[k], split=f"{split}_normal"))
        pos += n
    # Attack requests: as even as possible over the four primary types
    by_type = {t: [attacks[k] for k in rng.permutation(len(attacks)) if attacks[k]["ptype"] == t]
               for t in ATTACK_TYPES.values()}
    used = {t: 0 for t in by_type}
    alloc = {}
    for split, n in SIZES:
        # Fill rarest types first; a type that runs out leaves its share to the others
        want = {t: 0 for t in by_type}
        left = n
        while left > 0:
            avail = [t for t in rarity if used[t] + want[t] < len(by_type[t])]
            if not avail:
                break
            for t in avail:
                if left == 0:
                    break
                want[t] += 1
                left -= 1
        for t in rarity:
            for r in by_type[t][used[t]:used[t] + want[t]]:
                rows.append(dict(r, split=f"{split}_attack"))
            used[t] += want[t]
        alloc[split] = want
    info["attack_split_by_primary_type"] = alloc

    for i, r in enumerate(rows):
        r["id"] = f"{r['split']}_{i:05d}"
        r["n_segments"] = len(segments_of(r))
    # Checks: disjoint ids, texts and near-duplicate keys
    assert len({r["id"] for r in rows}) == len(rows)
    assert len({near_dup_key(r["text"]) for r in rows}) == len(rows), "near duplicate in two sets"
    with open(DATA / "splits.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # How often "comment" already is a parameter name
    def has_comment(r):
        return any(p["name"] == "comment" for p in r["params"])
    info["comment_param_exists"] = {
        "all_unique_requests": sum(has_comment(r) for r in recs),
        "pool_attack": sum(has_comment(r) for r in rows if r["split"] == "pool_attack"),
        "all_split_rows": sum(has_comment(r) for r in rows),
    }

    # Label check sample: 50 attacks and 50 normal requests from train_ml
    rng2 = np.random.default_rng(SEED)
    for lab, name in ((1, "train_ml_attack"), (0, "train_ml_normal")):
        cand = [r for r in rows if r["split"] == name]
        pick = rng2.choice(len(cand), size=50, replace=False)
        with open(DATA / f"label_check_{name}.txt", "w", encoding="utf-8") as f:
            for n, k in enumerate(pick):
                r = cand[k]
                f.write(f"### {n:02d} {r['id']} types={r['types']}\n{r['text'][:1200]}\n\n")

    # Table 1
    t1 = [
        ("raw rows", "all", info["file"]["rows"]),
        ("raw rows, normal label", "normal", info["file"]["normal_label_rows"]),
        ("raw rows, anomalous", "anomalous", info["file"]["anomalous_rows"]),
        ("selected (labels), attack", "attack", info["selection"]["attack_rows_kept"]),
        ("selected (labels), normal", "normal", info["selection"]["normal_rows_kept"]),
        ("with >= 1 parameter, attack", "attack", info["with_params"]["attack"]),
        ("with >= 1 parameter, normal", "normal", info["with_params"]["normal"]),
        ("after exact dedup, attack", "attack", info["exact_dedup"]["after_attack"]),
        ("after exact dedup, normal", "normal", info["exact_dedup"]["after_normal"]),
        ("after near dedup, attack", "attack", info["near_dedup"]["after_attack"]),
        ("after near dedup, normal", "normal", info["near_dedup"]["after_normal"]),
        ("values cut at 1500 chars", "both", info["values_cut_at_1500"]),
    ]
    for t in rarity:
        t1.append((f"unique attacks, primary type {t}", "attack", info["unique_attacks_by_primary_type"].get(t, 0)))
    for split, n in SIZES:
        for lab in ("attack", "normal"):
            sub = [r for r in rows if r["split"] == f"{split}_{lab}"]
            t1.append((f"split {split}_{lab}", lab, len(sub)))
    for t in rarity:
        t1.append((f"pool_attack, primary type {t}", "attack",
                   sum(1 for r in rows if r["split"] == "pool_attack" and r["ptype"] == t)))
    for split in ("pool_attack", "pool_normal"):
        sub = [r["n_segments"] for r in rows if r["split"] == split]
        t1.append((f"mean segments per request, {split}", "", f"{np.mean(sub):.3f}"))
    df1 = pd.DataFrame(t1, columns=["item", "class", "count"])
    df1.to_csv(TABLES / "table1_data.csv", index=False)
    with open(TABLES / "table1_data.tex", "w", encoding="utf-8") as f:
        f.write(df1.to_latex(index=False, escape=True))
    save_json(info, DATA / "data_info.json")
    print(json.dumps(info, indent=1)[:6000])
    print(df1.to_string(index=False))


if __name__ == "__main__":
    main()

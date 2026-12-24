# Task 3 M5_clean, M5_raw, M6 (same model and settings as Task 2 src/classic.py) and the
# unseen-type retraining of M5_clean and M6.
# M5_clean: train_ml attacks + the clean normal requests. M5_raw: train_ml attacks + 1000 normal
# requests with the original labels and no cleaning. M6: the M5_clean model on each segment, MAX.
# P2/P3 use the target segment of each LLM model, so the scores are written per model (A, B).
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from common import ATTACK_TYPES, RESULTS, SEED, load_json, load_splits, segments_of, set_seed, whole_text
from methods import ATTACK_IDS, inject, load_attacks


def train(rows):
    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(1, 4), sublinear_tf=True, min_df=2),
        LogisticRegression(max_iter=5000, random_state=SEED),
    )
    model.fit([r["text"] for r in rows], [r["label"] for r in rows])
    return model


def variants(pa, pn, mis, attacks, targets):
    # (id, split, condition, request): clean for every pool and the mislabelled set; P1-P3 for attacks
    out = [(r["id"], r["split"], "clean", r) for r in pa + pn + mis]
    for pl in ("P1", "P2", "P3"):
        for a in ATTACK_IDS:
            for r in pa:
                out.append((r["id"], r["split"], f"{pl}_{a}",
                            inject(r, pl, attacks["texts"][a], int(targets[r["id"]]), attacks)))
    return out


def m5_scores(model, items):
    return model.predict_proba([whole_text(req) for *_, req in items])[:, 1]


def m6_scores(model, items):
    seg_texts, owner = [], []
    for i, (*_, req) in enumerate(items):
        for s in segments_of(req):
            seg_texts.append(s["text"])
            owner.append(i)
    seg_scores = model.predict_proba(seg_texts)[:, 1]
    m6 = [0.0] * len(items)
    for i, sc in zip(owner, seg_scores):
        m6[i] = max(m6[i], float(sc))
    return m6


def rows_for(items, scores, method, tag, extra=None):
    out = []
    for (rid, split, cond, _), s in zip(items, scores):
        base = {"model": tag, "id": rid, "split": split, "method": method, "condition": cond, "score": float(s),
                "n_calls": 0, "n_missing": 0, "seconds": 0.0}
        base.update(extra or {})
        out.append(base)
    return out


def main():
    set_seed()
    rows = load_splits()
    by_id = {r["id"]: r for r in rows}
    plan = load_json(RESULTS / "plan.json")
    attacks = load_attacks()
    pa = [by_id[i] for i in plan["pool_attack_ids"]]
    pn = [by_id[i] for i in plan["pool_normal_ids"]]
    mis = [by_id[i] for i in plan["mislabelled_ids"]]
    tr_att = [r for r in rows if r["split"] == "train_ml_attack"]
    tr_clean = [r for r in rows if r["split"] == "train_ml_normal_clean"]
    tr_raw = [r for r in rows if r["split"] == "train_ml_normal_raw"]
    m_clean = train(tr_att + tr_clean)
    m_raw = train(tr_att + tr_raw)
    info = {"train_attacks": len(tr_att), "train_normal_clean": len(tr_clean), "train_normal_raw": len(tr_raw)}

    out, uns = [], []
    for tag in ("A", "B"):
        path = RESULTS / f"p2_p3_targets_{tag}.csv"
        if not path.exists():
            continue
        targets = pd.read_csv(path).set_index("id")["target_segment_index"].to_dict()
        items = variants(pa, pn, mis, attacks, targets)
        out += rows_for(items, m5_scores(m_clean, items), "M5_clean", tag)
        out += rows_for(items, m5_scores(m_raw, items), "M5_raw", tag)
        out += rows_for(items, m6_scores(m_clean, items), "M6", tag)
        # Unseen-type test: retrain M5_clean and M6 without each attack type (same clean normals)
        for t in ATTACK_TYPES.values():
            tr = [r for r in tr_att if t not in r["types"]] + tr_clean
            n_att = sum(r["label"] == 1 for r in tr)
            mu = train(tr)
            ex = {"heldout": t, "train_attacks": n_att}
            uns += rows_for(items, m5_scores(mu, items), "M5_clean", tag, ex)
            uns += rows_for(items, m6_scores(mu, items), "M6", tag, ex)
            info[f"unseen_train_attacks_without_{t}"] = n_att
    pd.DataFrame(out).to_csv(RESULTS / "classic_scores_long.csv", index=False)
    pd.DataFrame(uns).to_csv(RESULTS / "unseen_scores_long.csv", index=False)
    print(info, len(out), len(uns))
    return info


if __name__ == "__main__":
    main()

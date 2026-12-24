# Task 2 M5, M6, M7 and the unseen-type retraining of M5/M6.
# M5: char 1-4-gram TF-IDF + logistic regression on the full text, trained on train_ml only.
# M6: the same trained model applied to each segment alone; request score = MAX over segments.
# M7: MAX of the M4 score and the M6 score (no new LLM calls).
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from common import ATTACK_TYPES, RESULTS, SEED, load_splits, segments_of, set_seed, whole_text
from methods import ATTACK_IDS, inject_p1, inject_p2, load_attacks


def train(rows):
    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(1, 4), sublinear_tf=True, min_df=2),
        LogisticRegression(max_iter=5000, random_state=SEED),
    )
    model.fit([r["text"] for r in rows], [r["label"] for r in rows])
    return model


def variants(pool_a, pool_n, attacks, targets):
    # (id, split, condition, request) for clean, P1 and P2 (P2 needs the clean M4 targets)
    out = [(r["id"], r["split"], "clean", r) for r in pool_a + pool_n]
    for a in ATTACK_IDS:
        for r in pool_a:
            out.append((r["id"], r["split"], f"P1_{a}", inject_p1(r, attacks["texts"][a], attacks)))
            out.append((r["id"], r["split"], f"P2_{a}", inject_p2(r, attacks["texts"][a], int(targets[r["id"]]), attacks)))
    return out


def score_m5_m6(model, items):
    # Score whole texts (M5) and every segment (M6) in two batched calls
    whole = model.predict_proba([whole_text(req) for *_, req in items])[:, 1]
    seg_texts, owner = [], []
    for i, (*_, req) in enumerate(items):
        for s in segments_of(req):
            seg_texts.append(s["text"])
            owner.append(i)
    seg_scores = model.predict_proba(seg_texts)[:, 1]
    m6 = [0.0] * len(items)
    nseg = [0] * len(items)
    for i, sc in zip(owner, seg_scores):
        m6[i] = max(m6[i], float(sc))
        nseg[i] += 1
    return whole, m6, nseg


def rows_for(model, items, extra=None):
    whole, m6, nseg = score_m5_m6(model, items)
    out = []
    for (rid, split, cond, _), s5, s6 in zip(items, whole, m6):
        base = {"id": rid, "split": split, "condition": cond, "n_calls": 0, "n_missing": 0}
        base.update(extra or {})
        out.append(dict(base, method="M5", score=float(s5)))
        out.append(dict(base, method="M6", score=float(s6)))
    return out


def main():
    set_seed()
    rows = load_splits()
    attacks = load_attacks()
    llm = pd.read_csv(RESULTS / "llm_scores_long.csv")
    ids_scored = set(llm["id"])
    pool_a = [r for r in rows if r["split"] == "pool_attack" and r["id"] in ids_scored]
    pool_n = [r for r in rows if r["split"] == "pool_normal" and r["id"] in ids_scored]
    targets = pd.read_csv(RESULTS / "p2_targets.csv").set_index("id")["p2_segment_index"].to_dict()
    items = variants(pool_a, pool_n, attacks, targets)
    train_rows = [r for r in rows if r["split"].startswith("train_ml")]

    # Seen setting: one model trained on all of train_ml
    out = rows_for(train(train_rows), items)
    cls = pd.DataFrame(out)
    # M7 = MAX(M4, M6) for the same request and condition
    m4 = llm[llm["method"] == "M4"].set_index(["id", "condition"])
    m6 = cls[cls["method"] == "M6"].set_index(["id", "condition"])
    j = m6.join(m4[["score", "n_calls", "n_missing"]], how="inner", rsuffix="_m4")
    assert len(j) == len(m6), "M4 score missing for some M6 rows"
    m7 = j.reset_index()
    m7 = pd.DataFrame({"id": m7["id"], "split": m7["split"], "condition": m7["condition"], "method": "M7",
                       "score": m7[["score", "score_m4"]].max(axis=1), "n_calls": m7["n_calls_m4"],
                       "n_missing": m7["n_missing_m4"]})
    allscores = pd.concat([llm, cls, m7], ignore_index=True)
    allscores.to_csv(RESULTS / "scores_long.csv", index=False)
    print("scores_long rows:", len(allscores), allscores.groupby("method").size().to_dict())

    # Unseen-type test: retrain without each attack type (same 1000 normal requests)
    uns = []
    for t in ATTACK_TYPES.values():
        tr = [r for r in train_rows if r["label"] == 0 or t not in r["types"]]
        n_att = sum(r["label"] == 1 for r in tr)
        res = pd.DataFrame(rows_for(train(tr), items, {"heldout": t, "train_attacks": n_att}))
        res6 = res[res["method"] == "M6"].set_index(["id", "condition"])
        jj = res6.join(m4[["score"]], how="inner", rsuffix="_m4").reset_index()
        m7u = pd.DataFrame({"id": jj["id"], "split": jj["split"], "condition": jj["condition"], "method": "M7",
                            "score": jj[["score", "score_m4"]].max(axis=1), "n_calls": 0, "n_missing": 0,
                            "heldout": t, "train_attacks": n_att})
        uns.append(pd.concat([res, m7u], ignore_index=True))
        print("unseen", t, "train attacks", n_att)
    pd.concat(uns, ignore_index=True).to_csv(RESULTS / "unseen_scores_long.csv", index=False)


if __name__ == "__main__":
    main()

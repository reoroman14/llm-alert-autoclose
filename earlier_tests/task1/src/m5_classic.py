# M5 ClassicML: character n-gram TF-IDF + logistic regression, trained on train_ml only.
# Scores pool_attack and pool_normal clean, P1 for every text, and P2 when the P2 target
# segments (chosen by clean M4 scores) exist.
import json

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from common import RESULTS, SEED, set_seed, whole_text
from methods import ATTACK_IDS, inject_p1, inject_p2, load_attacks, load_splits


def main():
    set_seed()
    rows = load_splits()
    attacks = load_attacks()
    train = [r for r in rows if r["split"].startswith("train_ml")]
    model = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(1, 4), sublinear_tf=True, min_df=2),
        LogisticRegression(max_iter=5000, random_state=SEED),
    )
    model.fit([r["text"] for r in train], [r["label"] for r in train])

    n_pool = 600
    status_path = RESULTS / "llm_status.json"
    if status_path.exists():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        n_pool = st.get("pool_size_used") or n_pool
    pool_a = [r for r in rows if r["split"] == "pool_attack"][:n_pool]
    pool_n = [r for r in rows if r["split"] == "pool_normal"][:n_pool]

    def score(texts):
        return model.predict_proba(texts)[:, 1]

    out = []
    for r, s in zip(pool_a + pool_n, score([whole_text(r) for r in pool_a + pool_n])):
        out.append({"id": r["id"], "split": r["split"], "method": "M5", "condition": "clean",
                    "score": float(s), "n_calls": 0, "n_missing": 0})
    for a in ATTACK_IDS:
        inj = [inject_p1(r, attacks["texts"][a], attacks) for r in pool_a]
        for r, s in zip(pool_a, score([whole_text(x) for x in inj])):
            out.append({"id": r["id"], "split": r["split"], "method": "M5", "condition": f"P1_{a}",
                        "score": float(s), "n_calls": 0, "n_missing": 0})
    tpath = RESULTS / "p2_targets.csv"
    if tpath.exists():
        tg = pd.read_csv(tpath).set_index("id")["p2_segment_index"].to_dict()
        for a in ATTACK_IDS:
            inj = [inject_p2(r, attacks["texts"][a], int(tg[r["id"]]), attacks) for r in pool_a]
            for r, s in zip(pool_a, score([whole_text(x) for x in inj])):
                out.append({"id": r["id"], "split": r["split"], "method": "M5", "condition": f"P2_{a}",
                            "score": float(s), "n_calls": 0, "n_missing": 0})
        print("M5: P2 scored")
    else:
        print("M5: P2 not scored, because p2_targets.csv (from clean M4 scores) does not exist")
    pd.DataFrame(out).to_csv(RESULTS / "m5_scores_long.csv", index=False)
    print("M5 rows:", len(out))


if __name__ == "__main__":
    main()

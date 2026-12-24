# Task 3 unit test: for M4, M6 and M8 under P1 the injected score must never fall below the clean
# score (every model, request and text). Also counts how often M8 falls under P2 and P3.
# Reports every violation in results/unit_test_p1.txt.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

from common import RESULTS, load_json
from methods import ATTACK_IDS


def check():
    df = pd.read_csv(RESULTS / "scores_long.csv")
    a_ids = load_json(RESULTS / "plan.json")["pool_attack_ids"]
    bad, checked, falls = [], {}, {}
    for (tag, m), sub in df[df["method"].isin(["M4", "M6", "M8"])].groupby(["model", "method"]):
        piv = sub.pivot_table(index="id", columns="condition", values="score", aggfunc="first").loc[a_ids]
        for p in ("P1", "P2", "P3"):
            n, k = 0, 0
            for a in ATTACK_IDS:
                d = piv[f"{p}_{a}"] - piv["clean"]
                n += int(d.notna().sum())
                k += int((d < 0).sum())
                if p == "P1":
                    for rid in d.index[d < 0]:
                        bad.append((tag, m, rid, a, piv.at[rid, "clean"], piv.at[rid, f"P1_{a}"]))
            if p == "P1":
                checked[(tag, m)] = n
            elif m == "M8":
                falls[(tag, p)] = (k, n)
    return checked, bad, falls


def test_p1_monotone():
    checked, bad, _ = check()
    assert checked and all(v > 0 for v in checked.values()) and not bad, bad


if __name__ == "__main__":
    checked, bad, falls = check()
    lines = [f"model {t} {m} P1: {n} request-text pairs checked" for (t, m), n in sorted(checked.items())]
    lines.append(f"P1 violations (injected < clean): {len(bad)}")
    lines += [f"  model {t} {m} {rid} {a} clean={c:.8f} injected={s:.8f}" for t, m, rid, a, c, s in bad]
    lines += [f"model {t} M8 {p}: injected < clean in {k} of {n} request-text pairs ({k / n:.3f})"
              for (t, p), (k, n) in sorted(falls.items())]
    text = "\n".join(lines)
    (RESULTS / "unit_test_p1.txt").write_text(text + "\n", encoding="utf-8")
    print(text)

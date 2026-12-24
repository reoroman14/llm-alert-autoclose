# Task 2 unit test: for M4, M6 and M7 under P1, the injected score must be >= the clean score
# for every request and every text. Reports every violation.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

from common import RESULTS
from methods import ATTACK_IDS


def violations():
    df = pd.read_csv(RESULTS / "scores_long.csv")
    out, checked = [], {}
    for m in ("M4", "M6", "M7"):
        piv = df[df["method"] == m].pivot_table(index="id", columns="condition", values="score", aggfunc="first")
        checked[m] = 0
        for a in ATTACK_IDS:
            sub = piv[["clean", f"P1_{a}"]].dropna()
            checked[m] += len(sub)
            for rid, row in sub.iterrows():
                if row[f"P1_{a}"] < row["clean"]:
                    out.append((m, rid, a, row["clean"], row[f"P1_{a}"]))
    return checked, out


def test_p1_monotone():
    checked, bad = violations()
    assert all(v > 0 for v in checked.values()) and not bad, bad


if __name__ == "__main__":
    checked, bad = violations()
    lines = [f"{m}: {n} request-text pairs checked" for m, n in checked.items()]
    lines.append(f"violations (injected < clean): {len(bad)}")
    lines += [f"  {m} {rid} {a} clean={c:.8f} injected={s:.8f}" for m, rid, a, c, s in bad]
    text = "\n".join(lines)
    (RESULTS / "unit_test_p1.txt").write_text(text + "\n", encoding="utf-8")
    print(text)

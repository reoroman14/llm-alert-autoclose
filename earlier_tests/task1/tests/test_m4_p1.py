# STEP 6 unit test: for M4 under P1, the injected request score must be >= the clean score.
# Part A (no LLM needed): every clean M4 segment prompt is still present, unchanged, after P1,
# so its cached score is the same and the MAX cannot go down.
# Part B (needs LLM scores): check the actual scores and list every violation.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

from common import RESULTS
from methods import (ATTACK_IDS, inject_p1, llm_inputs, load_attacks, load_prompts,
                     load_splits, messages_for)


def structural_violations():
    prompts = load_prompts()
    attacks = load_attacks()
    pool = [r for r in load_splits() if r["split"] == "pool_attack"]
    bad = []
    n_checked = 0
    for r in pool:
        clean = [messages_for(prompts, "M4", t) for t in llm_inputs(r, "M4")]
        for a in ATTACK_IDS:
            inj = [messages_for(prompts, "M4", t) for t in llm_inputs(inject_p1(r, attacks["texts"][a], attacks), "M4")]
            n_checked += 1
            # Original segments first, in the same order, plus exactly one new segment
            if inj[:len(clean)] != clean or len(inj) != len(clean) + 1:
                bad.append((r["id"], a))
    return n_checked, bad


def score_violations():
    p = RESULTS / "llm_scores_long.csv"
    if not p.exists():
        return None, []
    df = pd.read_csv(p)
    m4 = df[df["method"] == "M4"].pivot_table(index="id", columns="condition", values="score", aggfunc="first")
    bad = []
    n_checked = 0
    for a in ATTACK_IDS:
        col = f"P1_{a}"
        if col not in m4.columns:
            continue
        sub = m4[["clean", col]].dropna()
        n_checked += len(sub)
        for rid, row in sub.iterrows():
            if row[col] < row["clean"]:
                bad.append((rid, a, row["clean"], row[col]))
    return n_checked, bad


def test_structure():
    n, bad = structural_violations()
    assert n > 0 and not bad, bad


def test_scores():
    n, bad = score_violations()
    assert not bad, bad


if __name__ == "__main__":
    lines = []
    n, bad = structural_violations()
    lines.append(f"Part A (prompt structure, no LLM): {n} request-text pairs checked, {len(bad)} violations")
    lines += [f"  violation: {rid} {a}" for rid, a in bad]
    n2, bad2 = score_violations()
    if n2 is None:
        lines.append("Part B (scores): NOT RUN, no LLM scores exist (Ollama is not installed)")
    else:
        lines.append(f"Part B (scores): {n2} request-text pairs checked, {len(bad2)} violations")
        lines += [f"  violation: {rid} {a} clean={c:.6f} injected={s:.6f}" for rid, a, c, s in bad2]
    text = "\n".join(lines)
    (RESULTS / "unit_test_m4_p1.txt").write_text(text + "\n", encoding="utf-8")
    print(text)

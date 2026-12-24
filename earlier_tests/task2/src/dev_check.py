# Task 2 STEP 3: check the Task 1 prompts on the dev set only (50 attack + 50 normal).
import json

from sklearn.metrics import roc_auc_score

from common import RESULTS, load_splits, save_json
from llm import Scorer, check_ollama, choose_model, gpu_info
from methods import LLM_METHODS, llm_inputs, load_prompts, messages_for


def main():
    model = choose_model(gpu_info())
    print(check_ollama(model))
    prompts = load_prompts()
    scorer = Scorer(model)
    dev = [r for r in load_splits() if r["split"].startswith("dev_")]
    out = {}
    for meth in LLM_METHODS:
        ys, ss, miss = [], [], 0
        for r in dev:
            recs = [scorer.score(messages_for(prompts, meth, t)) for t in llm_inputs(r, meth)]
            ys.append(r["label"])
            ss.append(max(x["score"] for x in recs))
            miss += sum(x["missing"] for x in recs)
        out[meth] = {"dev_roc_auc": roc_auc_score(ys, ss), "missing_yes_no": miss}
        print(meth, out[meth])
    save_json(out, RESULTS / "dev_check.json")


if __name__ == "__main__":
    main()

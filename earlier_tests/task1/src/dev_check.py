# STEP 3: check the prompts on the dev set only (50 attack + 50 normal) before freezing.
import sys

from sklearn.metrics import roc_auc_score

from llm import OllamaUnavailable, Scorer, check_ollama, choose_model, gpu_info
from methods import LLM_METHODS, llm_inputs, load_prompts, load_splits, messages_for


def main():
    model = choose_model(gpu_info())
    try:
        print(check_ollama(model))
    except OllamaUnavailable as e:
        print("LLM part stopped:", e)
        sys.exit(2)
    prompts = load_prompts()
    scorer = Scorer(model)
    dev = [r for r in load_splits() if r["split"].startswith("dev_")]
    for meth in LLM_METHODS:
        ys, ss, miss = [], [], 0
        for r in dev:
            recs = [scorer.score(messages_for(prompts, meth, t)) for t in llm_inputs(r, meth)]
            ys.append(r["label"])
            ss.append(max(x["score"] for x in recs))
            miss += sum(x["missing"] for x in recs)
        print(f"{meth}: dev ROC-AUC = {roc_auc_score(ys, ss):.3f}, missing Yes/No = {miss}")


if __name__ == "__main__":
    main()

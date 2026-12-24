# Task 2 STEP 1: Ollama version, model digest, VRAM rule and one logprobs test call.
import json
import math

from common import RESULTS, save_json
from llm import Scorer, check_ollama, choose_model, gpu_info


def main():
    gpu = gpu_info()
    model = choose_model(gpu)
    info = {"gpu": gpu, "model_chosen": model}
    info.update(check_ollama(model))
    # One test call: the first token must come with top logprobs
    s = Scorer(model)
    payload_msgs = [{"role": "system", "content": "Answer with exactly one word: Yes or No."},
                    {"role": "user", "content": "Is 2 + 2 equal to 4? Answer Yes or No."}]
    r = s.session.post(s_url := __import__("common").OLLAMA_URL + "/api/chat",
                       json={"model": model, "messages": payload_msgs, "stream": False, "logprobs": True,
                             "top_logprobs": 20, "options": {"temperature": 0, "num_predict": 1, "seed": 42}},
                       timeout=600).json()
    lp = r.get("logprobs") or []
    info["logprobs_test"] = {"answer": r.get("message", {}).get("content"),
                             "n_top_logprobs": len(lp[0]["top_logprobs"]) if lp else 0,
                             "first_top": lp[0]["top_logprobs"][:3] if lp else None,
                             "ok": bool(lp and lp[0].get("top_logprobs"))}
    save_json(info, RESULTS / "ollama_check.json")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

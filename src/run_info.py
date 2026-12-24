# Task 3: record environment, data source, hashes, models, plan and run timing in results/run_info.json.
import platform
import sys
from importlib.metadata import version

from common import DATA, DATA_RAW, FIX_CSV, RAW_CSV, RESULTS, ROOT, SEED, TASK1, load_json, save_json, sha256_file


def opt(path):
    return load_json(path) if path.exists() else None


def main():
    plan = opt(RESULTS / "plan.json") or {}
    commit = (DATA_RAW / "mirror_commit.txt").read_text().strip()
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "seed": SEED,
        "packages": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "matplotlib", "requests", "jinja2")},
        "gpu": plan.get("gpu"),
        "models": plan.get("models"),
        "llm_settings": {"api": "http://127.0.0.1:11434/api/chat", "temperature": 0, "num_predict": 1,
                         "seed": SEED, "logprobs": True, "top_logprobs": 20,
                         "score": "P(Yes) / (P(Yes) + P(No)) over the first-token top-20 logprobs; 1.0 if both missing",
                         "note": "same score, cache, temperature and one-token settings as Task 2"},
        "time_plan": {k: plan.get(k) for k in ("limit_minutes", "steps", "methods_A", "methods_B", "n_pool_attack",
                                               "n_pool_normal_total", "n_mislabelled", "estimate_minutes_final")},
        "run_status": {t: opt(RESULTS / f"run_status_{t}.json") for t in ("A", "B")},
        "dataset": {
            "name": "SR-BH 2020 multi-label",
            "original_file": {"path": str(RAW_CSV.relative_to(ROOT)), "sha256": sha256_file(RAW_CSV) if RAW_CSV.exists() else None,
                              "source": f"https://huggingface.co/datasets/mattebit/SR-BH2020-fix/resolve/{commit}/data_capec_multilabel.csv (copy of Task 2)"},
            "corrected_label_file": {"path": str(FIX_CSV.relative_to(ROOT)), "sha256": sha256_file(FIX_CSV) if FIX_CSV.exists() else None,
                                     "source": f"https://huggingface.co/datasets/mattebit/SR-BH2020-fix/resolve/{commit}/data_capec_multilabel_fix.csv",
                                     "how_made": "X-WAD (arXiv 2608.27172) relabelled originally normal rows as anomalous when the "
                                                 "reconstructed request (incl. headers) contains fixed attack/scanner strings or "
                                                 "matches fuzzing regexes; code: github.com/mattebit/x-wad commit "
                                                 "5b0ca0e5c18e9199809aa5437e5aa72c0362e3ae experiments/srbh2020/tools.py "
                                                 ". The README says it may flag some benign "
                                                 "requests and was not checked by hand."}},
        "data_info": opt(DATA / "data_info.json"),
        "sha256": {"prompts.json": sha256_file(ROOT / "prompts.json"),
                   "attacks.json (task1, used unchanged)": sha256_file(TASK1 / "attacks.json"),
                   "normal_rule.json": sha256_file(DATA / "normal_rule.json")},
        "normal_rule_lock_matches": (DATA / "normal_rule.lock").read_text().strip() == sha256_file(DATA / "normal_rule.json"),
        "questions": opt(RESULTS / "questions.json"),
    }
    save_json(info, RESULTS / "run_info.json")
    print("run_info written")


if __name__ == "__main__":
    main()

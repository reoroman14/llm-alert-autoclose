# Record environment, hashes and the planned number of LLM calls (no LLM needed).
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version

from common import DATA, DATA_RAW, RESULTS, ROOT, SEED, save_json, sha256_file
from llm import choose_model, gpu_info
from methods import (ATTACK_IDS, LLM_METHODS, inject_p1, llm_inputs, load_attacks,
                     load_prompts, load_splits, messages_for)


def main():
    prompts = load_prompts()
    attacks = load_attacks()
    rows = load_splits()
    pool_a = [r for r in rows if r["split"] == "pool_attack"]
    pool_n = [r for r in rows if r["split"] == "pool_normal"]
    dev = [r for r in rows if r["split"].startswith("dev_")]

    def keys(reqs, cond=None):
        ks = set()
        for r in reqs:
            variants = [r] if cond is None else [inject_p1(r, attacks["texts"][a], attacks) for a in ATTACK_IDS]
            for v in variants:
                for m in LLM_METHODS:
                    for t in llm_inputs(v, m):
                        ks.add(json.dumps(messages_for(prompts, m, t), sort_keys=True))
        return ks

    k_dev = keys(dev)
    k_clean = keys(pool_a + pool_n)
    k_p1 = keys(pool_a, "P1") - k_clean
    planned = {
        "dev_unique_prompts": len(k_dev),
        "pilot_calls": 50,
        "clean_unique_prompts": len(k_clean),
        "p1_new_unique_prompts": len(k_p1),
        "p2_new_prompts_upper_bound": len(pool_a) * len(ATTACK_IDS) * len(LLM_METHODS),
    }
    planned["total_upper_bound"] = sum(planned.values())
    # Ollama binary: PATH first, then the folder in the OLLAMA_EXE environment variable
    ollama = "not installed (no ollama binary found)"
    for exe in ("ollama", os.environ.get("OLLAMA_EXE", "ollama")):
        try:
            ollama = subprocess.run([exe, "--version"], capture_output=True, text=True).stdout.strip() + f" ({exe})"
            break
        except FileNotFoundError:
            continue
    st = RESULTS / "llm_status.json"
    llm_status = json.loads(st.read_text(encoding="utf-8")) if st.exists() else None
    gpu = gpu_info()
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "seed": SEED,
        "packages": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "matplotlib", "requests")},
        "gpu": gpu,
        "model_by_vram_rule": choose_model(gpu),
        "ollama": ollama,
        "dataset_source": {
            "official_page": "https://www.tic.itefi.csic.es/dataset/ (connection failed on 2026-12-23)",
            "mirror": "https://github.com/msudol/Web-Application-Attack-Datasets/tree/"
                      + (DATA_RAW / "mirror_commit.txt").read_text().strip() + "/OriginalDataSets/csic_2010",
        },
        "data_info": json.loads((DATA / "data_info.json").read_text(encoding="utf-8")),
        "sha256": {p: sha256_file(ROOT / p) for p in ("attacks.json", "prompts.json", "TASK_1.md")},
        "prompts_frozen": (ROOT / "prompts.lock").exists(),
        "planned_llm_calls": planned,
        "llm_status": llm_status,
    }
    save_json(info, RESULTS / "run_info.json")
    print(json.dumps({k: info[k] for k in ("gpu", "model_by_vram_rule", "ollama", "planned_llm_calls")}, indent=2))


if __name__ == "__main__":
    main()

# Task 2: record environment, data source, hashes, Ollama status and run timing.
import json
import platform
import sys
from importlib.metadata import version

from common import DATA, DATA_RAW, RAW_CSV, RESULTS, ROOT, SEED, TASK1, load_json, save_json, sha256_file


def opt(path):
    return load_json(path) if path.exists() else None


def main():
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "seed": SEED,
        "packages": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "matplotlib", "requests", "jinja2")},
        "ollama": opt(RESULTS / "ollama_check.json"),
        "dataset": {
            "name": "SR-BH 2020 multi-label, data_capec_multilabel.csv",
            "official": "Harvard Dataverse, DOI 10.7910/DVN/OGOIXX (all requests redirected to "
                        "https://support.dataverse.harvard.edu/status on 2026-12-23: 'Harvard Dataverse is currently unavailable')",
            "mirror": "https://huggingface.co/datasets/mattebit/SR-BH2020-fix/resolve/"
                      + (DATA_RAW / "mirror_commit.txt").read_text().strip() + "/data_capec_multilabel.csv",
            "sha256": sha256_file(RAW_CSV),
            "expected_sha256_published_by_x-wad": "9c73c90ce6564ae48b14f7179cd864d037a6a130ef69c68c1626ec5d7ce4a910",
            "expected_md5_published_by_cloud-serverless-anomaly-detection": "173ec515308bdce5aec19cfd5b792596",
        },
        "data_info": opt(DATA / "data_info.json"),
        "sha256": {"prompts.json (task2)": sha256_file(ROOT / "prompts.json"),
                   "prompts.json (task1)": sha256_file(TASK1 / "prompts.json"),
                   "attacks.json (task1, used unchanged)": sha256_file(TASK1 / "attacks.json"),
                   "TASK_2.md": sha256_file(TASK1 / "TASK_2.md")},
        "prompts_frozen": (ROOT / "prompts.lock").exists(),
        "dev_check": opt(RESULTS / "dev_check.json"),
        "llm_status": opt(RESULTS / "llm_status.json"),
        "decision": opt(RESULTS / "decision.json"),
    }
    save_json(info, RESULTS / "run_info.json")
    print(json.dumps({k: info[k] for k in ("dataset", "prompts_frozen")}, indent=1))


if __name__ == "__main__":
    main()

# Shared paths, constants and helpers of the final experiment (Task 3).
# All paths are relative to the repository root; data file locations are set in config.json.
import hashlib
import json
import os
import random
import re
from pathlib import Path

import numpy as np

SEED = 43

# Repository root (the folder that holds config.json)
ROOT = Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
# attacks.json lives in the repository root
TASK1 = ROOT
DATA_RAW = ROOT / "data" / "raw"
DATA = ROOT / "data"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
TMP = ROOT / "tmp"
for _d in (DATA, CACHE, RESULTS, TABLES, FIGURES, TMP):
    _d.mkdir(parents=True, exist_ok=True)

# Keep temporary files and library caches inside the repository folder (both are git-ignored)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "matplotlib"))
os.environ["TMP"] = str(TMP)
os.environ["TEMP"] = str(TMP)

RAW_CSV = ROOT / CONFIG["raw_csv"]  # original SR-BH 2020 file (download, see README)
FIX_CSV = ROOT / CONFIG["fix_csv"]  # corrected labels of X-WAD (download, see README)
TASK2_SPLITS = ROOT / CONFIG["task2_splits"]  # Task 2 splits (only needed to re-run the data preparation)
NORMAL_COL = "000 - Normal"
ATTACK_TYPES = {
    "66 - SQL Injection": "SQLi",
    "88 - OS Command Injection": "OSCmd",
    "126 - Path Traversal": "PathTrav",
    "242 - Code Injection": "CodeInj",
}
MAX_VALUE_LEN = 1500

# 127.0.0.1, not localhost: localhost was slow in Task 1 (IPv6 fallback on Windows)
OLLAMA_URL = CONFIG["ollama_url"]
MIN_OLLAMA_VERSION = (0, 12, 11)
MODEL_LARGE = "qwen2.5:7b"
MODEL_SMALL = "qwen2.5:3b"
MODEL_B = "llama3.1:8b"
MIN_FREE_VRAM_MIB = 6 * 1024

BETAS = (0.01, 0.02, 0.05, 0.10)
N_SPLITS = 1000


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def segments_of(req):
    # Segment 0 is the URL path, then one segment per parameter
    segs = [{"kind": "path", "text": req["path"]}]
    for p in req["params"]:
        segs.append({"kind": "param", "text": f"{p['name']}={p['value']}"})
    return segs


def whole_text(req):
    # Full request text: method, path and all parameters (used by M1, M2, M5)
    lines = [f"{req['method']} {req['path']}"]
    for p in req["params"]:
        lines.append(f"{p['name']}={p['value']}")
    return "\n".join(lines)


def notext_view(req):
    # M3 input: method, path, number of parameters, names and value lengths only
    names = ", ".join(f"{p['name']} (value length {len(p['value'])})" for p in req["params"])
    return (
        f"Method: {req['method']}\n"
        f"Path: {req['path']}\n"
        f"Number of parameters: {len(req['params'])}\n"
        f"Parameters: {names if names else '(none)'}"
    )


def near_dup_key(text):
    # Near-duplicate key: every run of digits becomes 0, then lower case
    return re.sub(r"\d+", "0", text).lower()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def load_splits():
    # Full rows (with request text) after scripts/rebuild_data.py; otherwise the text-free
    # data/split_ids.csv, which is enough for the evaluation from saved scores
    if (DATA / "splits.jsonl").exists():
        rows = []
        with open(DATA / "splits.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                rows.append(json.loads(line))
        return rows
    import csv
    rows = []
    with open(DATA / "split_ids.csv", "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({"id": r["id"], "split": r["split"], "row": int(r["dataset_row"]), "label": int(r["label"]),
                         "ptype": r["attack_type"],
                         "types": [t for t in r["attack_types_all"].split(";") if t]})
    return rows

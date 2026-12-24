# Task 2 shared paths, constants and request helpers (copied and adapted from Task 1 src/common.py).
import hashlib
import json
import os
import random
import re
from pathlib import Path

import numpy as np

SEED = 42

# Everything of Task 2 lives in this folder
ROOT = Path(__file__).resolve().parent.parent
TASK1 = ROOT.parent
DATA_RAW = ROOT / "data" / "raw"
DATA = ROOT / "data"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
TMP = ROOT / "tmp"
for _d in (DATA, CACHE, RESULTS, TABLES, FIGURES, TMP):
    _d.mkdir(parents=True, exist_ok=True)

# Keep temporary files and library caches inside task2
os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "matplotlib"))
os.environ["TMP"] = str(TMP)
os.environ["TEMP"] = str(TMP)

RAW_CSV = DATA_RAW / "data_capec_multilabel.csv"
NORMAL_COL = "000 - Normal"
ATTACK_TYPES = {
    "66 - SQL Injection": "SQLi",
    "88 - OS Command Injection": "OSCmd",
    "126 - Path Traversal": "PathTrav",
    "242 - Code Injection": "CodeInj",
}
MAX_VALUE_LEN = 1500

# 127.0.0.1, not localhost: localhost was slow in Task 1 (IPv6 fallback on Windows)
OLLAMA_URL = "http://127.0.0.1:11434"
MIN_OLLAMA_VERSION = (0, 12, 11)
MODEL_LARGE = "qwen2.5:7b"
MODEL_SMALL = "qwen2.5:3b"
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
    rows = []
    with open(DATA / "splits.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows

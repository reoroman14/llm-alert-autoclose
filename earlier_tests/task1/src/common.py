# Shared paths, constants and request parsing for Task 1.
import hashlib
import json
import os
import random
from pathlib import Path
from urllib.parse import unquote, unquote_plus

import numpy as np

# Fixed seed for every random step
SEED = 42

# All project files live inside this folder
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA = ROOT / "data"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
for _d in (DATA, CACHE, RESULTS, TABLES, FIGURES, ROOT / "tmp"):
    _d.mkdir(parents=True, exist_ok=True)

# Keep temporary files and library caches inside the project folder
os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "matplotlib"))
os.environ["TMP"] = str(ROOT / "tmp")
os.environ["TEMP"] = str(ROOT / "tmp")

RAW_FILES = {
    "normalTrafficTraining.txt": 0,
    "normalTrafficTest.txt": 0,
    "anomalousTrafficTest.txt": 1,
}

METHODS = ("GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS", "TRACE", "PATCH")

# Model settings (STEP 1)
OLLAMA_URL = "http://127.0.0.1:11434"  # 127.0.0.1 avoids a slow IPv6 fallback on Windows
MIN_OLLAMA_VERSION = (0, 12, 11)
MODEL_LARGE = "qwen2.5:7b"
MODEL_SMALL = "qwen2.5:3b"
MIN_FREE_VRAM_MIB = 6 * 1024

BETAS = (0.01, 0.02, 0.05, 0.10)
N_SPLITS = 1000


def set_seed(seed=SEED):
    # Fix the seed of every random generator we use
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


def read_raw_requests(path):
    # Split a CSIC 2010 text file into raw requests.
    # A request starts with a line "METHOD http://..."; headers follow until an
    # empty line; for requests with Content-Length the next non-empty line is the body.
    with open(path, "r", encoding="latin-1", newline="") as f:
        lines = f.read().replace("\r\n", "\n").split("\n")
    requests_ = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        first = line.split(" ", 1)[0]
        if first in METHODS and " http" in line:
            request_line = line
            headers = []
            i += 1
            while i < n and lines[i] != "":
                headers.append(lines[i])
                i += 1
            body = ""
            has_body = any(h.lower().startswith("content-length:") for h in headers)
            if has_body:
                # Skip the empty separator line, then read the body line
                i += 1
                while i < n and lines[i] == "":
                    i += 1
                if i < n:
                    body = lines[i]
                    i += 1
            requests_.append({"request_line": request_line, "headers": headers, "body": body})
        else:
            i += 1
    return requests_


def parse_header(h):
    # "Name: value" or "Name:value" -> (name, value)
    name, _, value = h.partition(":")
    return name.strip(), value.strip()


def split_params(raw, source):
    # Split a raw query or body string into (source, name, value) with one URL decode
    out = []
    if not raw:
        return out
    for part in raw.split("&"):
        if part == "":
            continue
        name, eq, value = part.partition("=")
        name_d = unquote_plus(name, encoding="latin-1")
        value_d = unquote_plus(value, encoding="latin-1")
        # Drop session IDs if they ever appear as parameters
        if name_d.strip().lower() in ("jsessionid", "sessionid", "sid"):
            continue
        out.append({"source": source, "name": name_d, "value": value_d})
    return out


def parse_request(raw):
    # Turn one raw request into method, path, parameters and kept headers
    method, rest = raw["request_line"].split(" ", 1)
    url = rest.rsplit(" HTTP/", 1)[0]
    # Remove scheme and host from the URL
    if "://" in url:
        url = url.split("://", 1)[1]
        url = "/" + url.split("/", 1)[1] if "/" in url else "/"
    path_raw, _, query = url.partition("?")
    # Drop ";jsessionid=..." style session IDs in the path
    path_raw = path_raw.split(";jsessionid=")[0]
    path = unquote(path_raw, encoding="latin-1")
    params = split_params(query, "query") + split_params(raw["body"], "body")
    headers = {}
    for h in raw["headers"]:
        name, value = parse_header(h)
        headers[name.lower()] = value
    return {"method": method, "path": path, "params": params, "headers": headers}


# Headers that are dropped although they vary:
# cookie holds the session ID; content-length and content-type only describe the
# body framing (content-type is present exactly for requests with a body).
DROP_HEADERS_ALWAYS = ("cookie", "content-length", "content-type")


def segments_of(req):
    # Segment 0 is the URL path, then one segment per parameter
    segs = [{"kind": "path", "text": req["path"]}]
    for p in req["params"]:
        segs.append({"kind": "param", "text": f"{p['name']}={p['value']}"})
    return segs


def whole_text(req):
    # Full request text used by M1, M2 and M5
    lines = [f"{req['method']} {req['path']}"]
    for name, value in req.get("kept_headers", []):
        lines.append(f"{name}: {value}")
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


def load_splits_ids():
    # Ordered ids of pool_attack and pool_normal (the file order is already random)
    a, n = [], []
    with open(DATA / "splits.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] == "pool_attack":
                a.append(r["id"])
            elif r["split"] == "pool_normal":
                n.append(r["id"])
    return a, n


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

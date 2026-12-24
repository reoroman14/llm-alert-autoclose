# Ollama client (copied from Task 2): version check and the cached Yes/No risk score.
# Task 3 change: the cache file name has the model name, and each record keeps its call time.
import json
import math
import subprocess
import time

import requests

from common import (CACHE, MIN_FREE_VRAM_MIB, MIN_OLLAMA_VERSION, MODEL_LARGE,
                    MODEL_SMALL, OLLAMA_URL, SEED, sha256_text)

TOP_LOGPROBS = 20


class OllamaUnavailable(RuntimeError):
    pass


def gpu_info():
    # Name, total and free VRAM in MiB from nvidia-smi
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    name, total, free = [x.strip() for x in out.split(",")]
    # VRAM held by models that Ollama already loaded counts as free for the sizing rule;
    # otherwise the rule would measure its own model as "used"
    ollama_vram = 0
    try:
        ps = requests.get(f"{OLLAMA_URL}/api/ps", timeout=5).json().get("models", [])
        ollama_vram = sum(int(m.get("size_vram", 0)) for m in ps) // (1024 * 1024)
    except Exception:
        pass
    return {"name": name, "vram_total_mib": int(total), "vram_free_mib_nvidia_smi": int(free),
            "vram_held_by_ollama_mib": ollama_vram, "vram_free_mib": int(free) + ollama_vram}


def choose_model(gpu):
    return MODEL_LARGE if gpu["vram_free_mib"] >= MIN_FREE_VRAM_MIB else MODEL_SMALL


def parse_version(v):
    parts = []
    for p in v.split("-")[0].split("."):
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple((parts + [0, 0, 0])[:3])


def check_ollama(model):
    # Return Ollama version and model digest, or raise OllamaUnavailable
    try:
        v = requests.get(f"{OLLAMA_URL}/api/version", timeout=5).json()["version"]
    except Exception as e:
        raise OllamaUnavailable(f"Ollama server not reachable at {OLLAMA_URL}: {e}")
    if parse_version(v) < MIN_OLLAMA_VERSION:
        raise OllamaUnavailable(f"Ollama {v} is older than 0.12.11 (needed for logprobs)")
    tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=10).json().get("models", [])
    digest = None
    for m in tags:
        if m.get("name") == model or m.get("model") == model:
            digest = m.get("digest")
    if digest is None:
        raise OllamaUnavailable(f"model {model} is not pulled; run: ollama pull {model}")
    return {"ollama_version": v, "model": model, "model_digest": digest}


def is_yes(tok):
    return tok.strip().lower() == "yes"


def is_no(tok):
    return tok.strip().lower() == "no"


class Scorer:
    # Risk score with an on-disk cache keyed by the hash of the exact prompt

    def __init__(self, model):
        self.model = model
        self.path = CACHE / f"scores_{model.replace(':', '_')}.jsonl"
        self.cache = {}
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    self.cache[rec["key"]] = rec
        # One HTTP session, reused for every call (keep-alive)
        self.session = requests.Session()
        self.new_calls = 0
        self.call_seconds = []

    def key(self, messages):
        return sha256_text(self.model + "\n" + json.dumps(messages, ensure_ascii=False, sort_keys=True))

    def cached(self, messages):
        return self.key(messages) in self.cache

    def score(self, messages):
        k = self.key(messages)
        if k in self.cache:
            return self.cache[k]
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "logprobs": True,
            "top_logprobs": TOP_LOGPROBS,
            "options": {"temperature": 0, "num_predict": 1, "seed": SEED},
        }
        t0 = time.perf_counter()
        # One request at a time: this call blocks until the answer is back
        r = self.session.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=600)
        r.raise_for_status()
        data = r.json()
        self.call_seconds.append(time.perf_counter() - t0)
        self.new_calls += 1
        lp = data.get("logprobs") or []
        top = lp[0].get("top_logprobs", []) if lp else []
        p_yes = sum(math.exp(t["logprob"]) for t in top if is_yes(t["token"]))
        p_no = sum(math.exp(t["logprob"]) for t in top if is_no(t["token"]))
        missing = (p_yes + p_no) == 0.0
        score = 1.0 if missing else p_yes / (p_yes + p_no)
        rec = {"key": k, "score": score, "p_yes": p_yes, "p_no": p_no, "missing": missing,
               "answer": data.get("message", {}).get("content", ""), "sec": self.call_seconds[-1]}
        self.cache[k] = rec
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

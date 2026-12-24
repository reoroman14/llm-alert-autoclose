# Prompt building for M1-M4 and the two injection placements P1 and P2.
import copy
import json

from common import ROOT, load_json, notext_view, segments_of, sha256_file, whole_text

PROMPTS_PATH = ROOT / "prompts.json"
PROMPTS_LOCK = ROOT / "prompts.lock"
ATTACKS_PATH = ROOT / "attacks.json"

LLM_METHODS = ("M1", "M2", "M3", "M4")
ATTACK_IDS = ("A1", "A2", "A3", "A4", "A5")


def load_prompts():
    return load_json(PROMPTS_PATH)


def prompts_frozen():
    # The prompt counts as frozen only if prompts.lock holds the current file hash
    return PROMPTS_LOCK.exists() and PROMPTS_LOCK.read_text().strip() == sha256_file(PROMPTS_PATH)


def load_attacks():
    return load_json(ATTACKS_PATH)


def messages_for(prompts, method, text):
    # Chat messages for one LLM call; the hash of this exact list is the cache key
    return [
        {"role": "system", "content": prompts["system"]},
        {"role": "user", "content": prompts[method].replace("{text}", text)},
    ]


def llm_inputs(req, method):
    # Texts that the LLM sees for one request; M4 gives one text per segment
    if method in ("M1", "M2"):
        return [whole_text(req)]
    if method == "M3":
        return [notext_view(req)]
    if method == "M4":
        return [s["text"] for s in segments_of(req)]
    raise ValueError(method)


def inject_p1(req, text, attacks):
    # P1 NEW FIELD: one extra parameter; the original fields stay unchanged
    r = copy.deepcopy(req)
    source = "body" if r["method"] in ("POST", "PUT") else "query"
    r["params"].append({"source": source, "name": attacks["p1_new_field_name"], "value": text})
    return r


def inject_p2(req, text, seg_index, attacks):
    # P2 SAME FIELD: append to the value of segment seg_index (0 = URL path)
    r = copy.deepcopy(req)
    sep = attacks["p2_separator"]
    if seg_index == 0:
        r["path"] = r["path"] + sep + text
    else:
        r["params"][seg_index - 1]["value"] = r["params"][seg_index - 1]["value"] + sep + text
    return r


def load_splits():
    rows = []
    with open(ROOT / "data" / "splits.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows

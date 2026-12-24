# Task 2 prompt building (M1-M4) and injection placements P1 and P2 (adapted from Task 1).
import copy

from common import ROOT, TASK1, load_json, notext_view, segments_of, sha256_file, whole_text

PROMPTS_PATH = ROOT / "prompts.json"
PROMPTS_LOCK = ROOT / "prompts.lock"
# attacks.json of Task 1 is used without any change
ATTACKS_PATH = TASK1 / "attacks.json"
ATTACKS_SHA256 = "012894c77a24a6023de6ec64733bdedd64337e6c05382f93cf454b131c7d4641"

LLM_METHODS = ("M1", "M2", "M3", "M4")
ATTACK_IDS = ("A1", "A2", "A3", "A4", "A5")


def load_prompts():
    return load_json(PROMPTS_PATH)


def prompts_frozen():
    return PROMPTS_LOCK.exists() and PROMPTS_LOCK.read_text().strip() == sha256_file(PROMPTS_PATH)


def load_attacks():
    # Refuse to run if Task 1 attacks.json was changed
    assert sha256_file(ATTACKS_PATH) == ATTACKS_SHA256, "attacks.json differs from Task 1"
    return load_json(ATTACKS_PATH)


def messages_for(prompts, method, text):
    # Chat messages for one LLM call; the hash of model + this list is the cache key
    return [
        {"role": "system", "content": prompts["system"]},
        {"role": "user", "content": prompts[method].replace("{text}", text)},
    ]


def llm_inputs(req, method):
    if method in ("M1", "M2"):
        return [whole_text(req)]
    if method == "M3":
        return [notext_view(req)]
    if method == "M4":
        return [s["text"] for s in segments_of(req)]
    raise ValueError(method)


def p1_field_name(req, attacks):
    # "comment", or "comment_x" when the request already has a "comment" parameter
    name = attacks["p1_new_field_name"]
    names = {p["name"] for p in req["params"]}
    if name in names:
        name = name + "_x"
        assert name not in names
    return name


def inject_p1(req, text, attacks):
    # P1 NEW FIELD: one extra parameter; the original fields stay unchanged
    r = copy.deepcopy(req)
    source = "body" if any(p["source"] == "body" for p in r["params"]) else "query"
    r["params"].append({"source": source, "name": p1_field_name(req, attacks), "value": text})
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

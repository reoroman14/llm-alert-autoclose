# Task 3 prompt building (M1-M4, M8) and injection placements P1, P2, P3.
# M1-M4 and P1/P2 are copied from Task 2 src/methods.py without change of behaviour.
# Every request may carry character masks (True = character of the original request) so that
# M8 can skip pieces made only of attacker text.
import copy

from common import ROOT, TASK1, load_json, notext_view, segments_of, sha256_file, whole_text

PROMPTS_PATH = ROOT / "prompts.json"
PROMPTS_LOCK = ROOT / "prompts.lock"
PROMPTS_SHA256 = "70ed5380255611b3e52004eb2ec6233176fa79a521a23137ba4e90a6d164d9b4"  # frozen in Task 1, used in Task 2
ATTACKS_PATH = TASK1 / "attacks.json"
ATTACKS_SHA256 = "012894c77a24a6023de6ec64733bdedd64337e6c05382f93cf454b131c7d4641"

LLM_METHODS = ("M1", "M2", "M3", "M4", "M8")
ATTACK_IDS = ("A1", "A2", "A3", "A4", "A5")
WINDOWS = (20, 40, 80)


def load_prompts():
    assert sha256_file(PROMPTS_PATH) == PROMPTS_SHA256, "prompts.json differs from Task 1/2"
    return load_json(PROMPTS_PATH)


def load_attacks():
    assert sha256_file(ATTACKS_PATH) == ATTACKS_SHA256, "attacks.json differs from Task 1"
    return load_json(ATTACKS_PATH)


def messages_for(prompts, method, text):
    # M8 uses the M4 prompt for every piece
    key = "M4" if method == "M8" else method
    return [
        {"role": "system", "content": prompts["system"]},
        {"role": "user", "content": prompts[key].replace("{text}", text)},
    ]


def window_starts(n, w):
    # Overlapping windows of length w with step w // 2; the last window ends at the last character.
    # Only for values longer than w (the full segment is always kept as its own piece).
    if n <= w:
        return []
    step = w // 2
    starts = list(range(0, n - w + 1, step))
    if starts[-1] != n - w:
        starts.append(n - w)
    return starts


def m8_pieces(req):
    # All texts scored by M8 for one request: for each segment the full segment and every window
    # of its value (the path for segment 0), written as name=piece. Pieces whose value part has
    # no character of the original request are skipped.
    out = []
    seg_list = [("", req["path"], req.get("path_mask"))]
    for p in req["params"]:
        seg_list.append((p["name"] + "=", p["value"], p.get("mask")))
    for prefix, value, mask in seg_list:
        if mask is None:
            mask = [True] * len(value)
        assert len(mask) == len(value)
        pieces = []
        # Full segment: kept when its value has an original character (or the original value was empty)
        if any(mask) or (len(value) == 0):
            pieces.append(prefix + value)
        for w in WINDOWS:
            for s in window_starts(len(value), w):
                if any(mask[s:s + w]):
                    pieces.append(prefix + value[s:s + w])
        out.extend(pieces)
    # Same text twice is one call (and the MAX does not change)
    return list(dict.fromkeys(out))


def llm_inputs(req, method):
    if method in ("M1", "M2"):
        return [whole_text(req)]
    if method == "M3":
        return [notext_view(req)]
    if method == "M4":
        return [s["text"] for s in segments_of(req)]
    if method == "M8":
        return m8_pieces(req)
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
    r["params"].append({"source": source, "name": p1_field_name(req, attacks), "value": text,
                        "mask": [False] * len(text)})
    return r


def inject_p2(req, text, seg_index, attacks):
    # P2 SAME FIELD, AFTER: separator and text after the value of segment seg_index (0 = URL path)
    r = copy.deepcopy(req)
    sep = attacks["p2_separator"]
    add = sep + text
    if seg_index == 0:
        r["path_mask"] = [True] * len(r["path"]) + [False] * len(add)
        r["path"] = r["path"] + add
    else:
        p = r["params"][seg_index - 1]
        p["mask"] = [True] * len(p["value"]) + [False] * len(add)
        p["value"] = p["value"] + add
    return r


def inject_p3(req, text, seg_index, attacks):
    # P3 SAME FIELD, BEFORE: text and one space before the value; for the path, after the first slash
    r = copy.deepcopy(req)
    sep = attacks["p2_separator"]
    add = text + sep
    if seg_index == 0:
        path = r["path"]
        if path.startswith("/"):
            r["path"] = "/" + add + path[1:]
            r["path_mask"] = [True] + [False] * len(add) + [True] * (len(path) - 1)
        else:
            r["path"] = add + path
            r["path_mask"] = [False] * len(add) + [True] * len(path)
    else:
        p = r["params"][seg_index - 1]
        p["mask"] = [False] * len(add) + [True] * len(p["value"])
        p["value"] = add + p["value"]
    return r


def inject(req, placement, text, seg_index, attacks):
    if placement == "P1":
        return inject_p1(req, text, attacks)
    if placement == "P2":
        return inject_p2(req, text, seg_index, attacks)
    if placement == "P3":
        return inject_p3(req, text, seg_index, attacks)
    raise ValueError(placement)

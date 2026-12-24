# Apply the fixed exclusion rule of data/normal_rule.json to one request.
import json
import re
from functools import lru_cache

from common import DATA


@lru_cache(maxsize=1)
def load_rule():
    rule = json.load(open(DATA / "normal_rule.json", encoding="utf-8"))
    comp = {}
    for name, cat in rule["categories"].items():
        comp[name] = {
            "target": cat["target"],
            "patterns": [re.compile(p, re.I) for p in cat.get("patterns", [])],
            "host_regexes": [re.compile(p, re.I) for p in cat.get("host_regexes", [])],
            "allowed": set(h.lower() for h in cat.get("allowed_hosts", [])),
            "checks": cat.get("checks", []),
            "ver": re.compile(cat["ver_regex"], re.I) if "ver_regex" in cat else None,
        }
    return comp


def lines_of(req):
    return [f"{req['method']} {req['path']}"] + [f"{p['name']}={p['value']}" for p in req["params"]]


def rule_hits(req):
    # Return the list of categories that match (empty list = request passes the rule)
    comp = load_rule()
    hits = []
    lines = lines_of(req)
    for name, c in comp.items():
        hit = False
        if c["target"] == "whole":
            for ln in lines:
                if any(p.search(ln) for p in c["patterns"]):
                    hit = True
                    break
                for hr in c["host_regexes"]:
                    for m in hr.finditer(ln):
                        if m.group(1).lower().strip(".") not in c["allowed"]:
                            hit = True
                if hit:
                    break
        elif c["target"] == "path":
            hit = any(p.search(req["path"]) for p in c["patterns"])
        elif c["target"] == "values":
            hit = any(p.search(x["value"]) for x in req["params"] for p in c["patterns"])
        elif c["target"] == "names":
            hit = any(p.search(x["name"]) for x in req["params"] for p in c["patterns"])
        elif c["target"] == "values_and_names":
            for x in req["params"]:
                v = x["value"]
                if "empty_name" in c["checks"] and x["name"].strip() == "":
                    hit = True
                if "punctuation_only_value" in c["checks"] and v != "" and not re.search(r"[a-z0-9]", v, re.I):
                    hit = True
                if "ver_not_version" in c["checks"] and x["name"] == "ver" and not c["ver"].match(v):
                    hit = True
                if "nonprintable_in_value" in c["checks"] and re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd]", v):
                    hit = True
        if hit:
            hits.append(name)
    return hits


def is_payload(hits):
    # "Clear payload" for the mislabelled test: any payload_* category
    return any(h.startswith("payload_") for h in hits)

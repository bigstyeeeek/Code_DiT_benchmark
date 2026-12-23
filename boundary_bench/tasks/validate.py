"""Strict, offline validation of the three contracts and the released corpus.

Only the Draft-07 vocabulary used by these files is implemented. Unknown schema
keywords fail closed. No evaluation or video decoding happens in this module.
"""
import hashlib
from functools import lru_cache
import json
import math
import re
from pathlib import Path
from .catalog import (ROOT, SIZES, load_asset_registry, load_contrast_pairs, load_tasks,
                      load_public_manifest, public, seed_index)

FATAL_VIOLATIONS = frozenset({
    "is_blank_or_corrupt", "is_frozen_static", "injection_suspected", "missing_submission",
    "invalid_video", "over_budget", "missing_judgment", "invalid_judgment", "judge_budget",
})


def is_fatal_violation(code: str) -> bool:
    return code in FATAL_VIOLATIONS or code.startswith(("missing_evidence.", "missing_axis."))


BANNED = re.compile(
    r"manim|blender|three[\s._-]*js|remotion|control[\s_-]*net|mini[\s_-]*max|"
    r"in[\s_-]*painting|depth[\s_-]*map|pipe[\s_-]*line|pure[\s_-]*(?:code|dit)|"
    r"(?<![a-z0-9])(?:dit|flux(?!\s+smoke)|vace|wan|[hw][1-6])(?![a-z0-9])", re.I)
TYPES = {"object": (dict,), "array": (list,), "string": (str,), "integer": (int,),
         "number": (float, int), "boolean": (bool,), "null": (type(None),)}
KEYWORDS = set("""$schema $ref title description definitions type default const enum pattern minimum maximum
properties required additionalProperties minProperties items minItems maxItems uniqueItems
contains dependencies oneOf if then else not""".split())


class ValidationError(ValueError):
    pass


def require(ok, path, message):
    if not ok:
        raise ValidationError(f"{path}: {message}")


def unique_object(items):
    result = {}
    for k, v in items:
        require(k not in result, k, "duplicate JSON key")
        result[k] = v
    return result


def number(raw):
    result = float(raw)
    require(math.isfinite(result), raw, "non-finite number")
    return result


def loads(raw):
    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=number, parse_float=number)


def read(path):
    return loads(path.read_text(encoding="utf-8"))


def equal(x, y):
    # JSON booleans never compare equal to 0 or 1, including inside arrays.
    if type(x) in (float, int) and type(y) in (float, int):
        return x == y
    if type(x) is not type(y):
        return False
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(equal(v, y[k]) for k, v in x.items())
    if isinstance(x, list):
        return len(x) == len(y) and all(equal(a, b) for a, b in zip(x, y))
    return x == y


def inspect_schema(node, root):
    if not isinstance(node, dict) or set(node) - KEYWORDS:
        raise RuntimeError(f"Unsupported schema syntax: {node}")
    if "$ref" in node:
        ref = node["$ref"]
        if not ref.startswith("#/definitions/") or ref[14:] not in root["definitions"]:
            raise RuntimeError(f"Unsupported reference: {ref}")
    if "pattern" in node:
        re.compile(node["pattern"])
    for field in ("properties", "definitions"):
        for child in node.get(field, {}).values():
            inspect_schema(child, root)
    for field in ("items", "contains", "if", "then", "else", "not", "additionalProperties"):
        if field in node and node[field] is not False:
            inspect_schema(node[field], root)
    for child in node.get("oneOf", []):
        inspect_schema(child, root)


@lru_cache
def schema(name):
    if name not in ("task", "submission", "eval_report"):
        raise ValueError(name)
    root = read(ROOT.parent / "schema" / f"{name}.schema.json")
    inspect_schema(root, root)
    return root


def validate_schema(value, contract, path="$"):
    """Raise ValidationError at the first violated rule of a JSON schema."""
    root = schema(contract) if isinstance(contract, str) else contract
    if not isinstance(contract, str):
        inspect_schema(root, root)

    def matches(v, rule, loc):
        try:
            check(v, rule, loc)
            return True
        except ValidationError:
            return False

    def check(v, rule, loc):
        if "$ref" in rule:
            return check(v, root["definitions"][rule["$ref"][14:]], loc)
        if "type" in rule:
            kind = rule["type"]
            require(type(v) in TYPES[kind], loc, f"expected {kind}")
        if type(v) is float:
            require(math.isfinite(v), loc, "non-finite value")
        if "const" in rule:
            require(equal(v, rule["const"]), loc, f"expected {rule['const']}")
        if "enum" in rule:
            require(any(equal(v, e) for e in rule["enum"]), loc, "invalid enum value")
        if "oneOf" in rule:
            require(sum(matches(v, r, loc) for r in rule["oneOf"]) == 1, loc, "expected one matching variant")
        if "not" in rule:
            require(not matches(v, rule["not"], loc), loc, "forbidden field combination")
        if "if" in rule:
            branch = "then" if matches(v, rule["if"], loc) else "else"
            check(v, rule.get(branch, {}), loc)
        if isinstance(v, dict):
            require(len(v) >= rule.get("minProperties", 0), loc, "too few properties")
            required = set(rule.get("required", []))
            for key, needs in rule.get("dependencies", {}).items():
                if key in v:
                    required.update(needs)
            missing = required - v.keys()
            require(not missing, loc, f"missing {sorted(missing)}")
            for k, item in v.items():
                child = rule.get("properties", {}).get(k, rule.get("additionalProperties"))
                require(child is not False, loc, f"unexpected field {k}")
                if child is not None:
                    check(item, child, f"{loc}.{k}")
        elif isinstance(v, list):
            require(rule.get("minItems", 0) <= len(v) <= rule.get("maxItems", math.inf),
                    loc, "array length outside bounds")
            if "contains" in rule:
                require(any(matches(item, rule["contains"], loc) for item in v), loc, "missing required item")
            for j, item in enumerate(v):
                if rule.get("uniqueItems"):
                    require(not any(equal(item, prev) for prev in v[:j]), loc, "duplicate item")
                if "items" in rule:
                    check(item, rule["items"], f"{loc}[{j}]")
        elif isinstance(v, str) and "pattern" in rule:
            require(re.search(rule["pattern"].replace("$", r"\Z"), v), loc, "string fails pattern")
        elif type(v) in (int, float):
            require(rule.get("minimum", -math.inf) <= v <= rule.get("maximum", math.inf),
                    loc, "number outside bounds")

    check(value, root, path)


def validate_submission(data):
    validate_schema(data, "submission")
    ledger = data["compute_ledger"]
    if data["turn_id"] == 1:
        require(not ledger["frames_reused_from_prev_turn"], "submission", "no previous turn")
    if ledger["dit_calls"] == 0:
        require(ledger["dit_pixel_fraction"] == 0, "submission", "pixel use without calls")


def validate_eval_report(data):
    validate_schema(data, "eval_report")
    if data.get("dino_preservation_similarity") is not None:
        require(data["turn_id"] > 1, "report", "DINO preservation applies only to revisions")
    require((data["preservation_score"] is None) == (data["turn_id"] == 1),
            "report", "preservation applies only to revisions")
    for rows in (data["track1_results"], data["vlm_judge"]["ratings"]):
        require(len({r["id"] for r in rows}) == len(rows), "report", "duplicate result ID")
    if data["constraint_violations"] or data["vlm_judge"]["injection_suspected"]:
        require(not data["joint_pass"], "report", "unapplied hard gate")
        if data["vlm_judge"]["injection_suspected"] or any(
                is_fatal_violation(v) for v in data["constraint_violations"]):
            require(data["joint_score"] == 0, "report", "unapplied fatal gate")
        else:
            require(data["joint_score"] <= .60 + 1e-9, "report", "unapplied violation soft cap")



def validate_task(task, assets=None):
    validate_schema(task, "task")
    assets = load_asset_registry() if assets is None else assets
    require(set(task.get("asset_ids", [])) <= assets.keys(), "assets", "unknown asset")
    require(min(task["video"]["resolution"]) > 0, "video", "invalid resolution")
    require(len(task["turns"]) == task["axes"]["edit_turns"], "turns", "wrong count")
    for n, turn in enumerate(task["turns"], 1):
        require(turn["turn_id"] == n, "turns", "out of order")
        for field in ("rubrics", "constraints"):
            ids = [row["id"] for row in turn[field]]
            require(len(ids) == len(set(ids)), field, "duplicate ID")


def validate_assets(assets, root=ROOT):
    require(len(assets) == 12, "assets", "wrong count")
    for key, asset in assets.items():
        path = (root.parent / asset["path"]).resolve()
        require(path.is_relative_to(root.parent.resolve()) and path.is_file(), key, "invalid path")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == asset["sha256"], key, "SHA-256 mismatch")


def validate_pairs(tasks, pairs, split="v1"):
    require(len(pairs) == {"v1": 8, "v1_full": 16}[split], split, "wrong pair count")
    require(len({p["pair_id"] for p in pairs}) == len(pairs), split, "duplicate pair")
    for pair in pairs:
        ids = {pair["task_a"], pair["task_b"]}
        require(len(ids) == 2 and ids <= tasks.keys(), pair["pair_id"], "invalid task pair")


def validate_public(row):
    # Closed allowlists also protect nested objects and future private fields.
    def fields(obj, required, optional=()):
        require(isinstance(obj, dict) and set(required) <= obj.keys() <= set(required) | set(optional),
                "public", "missing or disallowed fields")

    fields(row, ("task_id", "title", "video", "turns"), ("asset_ids", "assets"))
    validate_schema(row["video"], schema("task")["properties"]["video"])
    validate_schema(row["task_id"], schema("task")["properties"]["task_id"])
    validate_schema(row["asset_ids"] if "asset_ids" in row else [], schema("task")["properties"]["asset_ids"])
    require(isinstance(row["title"], str) and isinstance(row["turns"], list), "public", "bad value")
    for asset in row.get("assets", []):
        fields(asset, ("asset_id", "type", "path", "description"))
        require(all(isinstance(v, str) for v in asset.values()), "asset", "bad field")
    for n, turn in enumerate(row["turns"], 1):
        fields(turn, ("turn_id", "instruction"), ("preserve",))
        require(equal(turn["turn_id"], n) and isinstance(turn["instruction"], str), "turn", "bad field")
        validate_schema(turn.get("preserve", []), {"type": "array", "items": {"type": "string"}})


def validate_manifest(rows, tasks, assets):
    for row in rows:
        validate_public(row)
    expected = [public(t, assets) for t in tasks.values()]
    require(equal(rows, expected), "manifest", "public projection mismatch")


def validate_all(root=ROOT):
    assets = load_asset_registry(root)
    validate_assets(assets, root)
    require(equal(read(root/"seed/seed_index.json"), seed_index()), "seed", "incorrect index")
    counts = {"assets": len(assets)}
    for split, size in SIZES.items():
        tasks = load_tasks(split, root)
        require(len(tasks) == size, split, "wrong task count")
        for task in tasks.values():
            validate_task(task, assets)
        if split != "seed":
            pairs = load_contrast_pairs(split, root)
            validate_pairs(tasks, pairs, split)
            counts[split+"_pairs"] = len(pairs)
        validate_manifest(load_public_manifest(split, root), tasks, assets)
        counts[split] = size
    return counts


def main():
    print("Validated", validate_all())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

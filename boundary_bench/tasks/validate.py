"""Strict, offline validation of the three v2 contracts and the released corpus.

Only the Draft-07 vocabulary used by these files is implemented. Unknown schema
keywords fail closed. No evaluation or video decoding happens in this module.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
import re
from pathlib import Path
import sys
import unicodedata

from .catalog import ROOT, DOMAINS, REGIMES, catalog

SEEDS = "C1_01 C2_01 D1_01 D2_01 B1_01 B2_01 B3_01 B4_01".split()
SIZES = dict(C1=4, C2=4, C3=4, C4=4, D1=6, D2=5, D3=5, B1=7, B2=7, B3=7, B4=7)
IDS = {f"{p}_{n:02}" for p, size in SIZES.items() for n in range(1, size+1)}
EDITS = set("C2_01 D3_01 B1_02".split()) | {f"B3_0{n}" for n in range(1, 8)}
TRIPLES = {"B3_03", "B3_05", "B3_06"}
BANNED = re.compile(
    r"manim|blender|three[\s._-]*js|remotion|control[\s_-]*net|mini[\s_-]*max|"
    r"in[\s_-]*painting|depth[\s_-]*map|pipe[\s_-]*line|pure[\s_-]*(?:code|dit)|"
    r"(?<![a-z0-9])(?:dit|flux|vace|wan|[hw][1-6])(?![a-z0-9])", re.I)
TYPES = {"object": (dict,), "array": (list,), "string": (str,), "integer": (int,),
         "number": (float, int), "boolean": (bool,), "null": (type(None),)}
KEYWORDS = set("""$schema $ref title description definitions type const enum pattern minimum maximum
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
    """Raise ValidationError at the first violated rule of a v2 JSON schema."""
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
            require(re.search(rule["pattern"], v), loc, "string fails pattern")
        elif type(v) in (int, float):
            require(rule.get("minimum", -math.inf) <= v <= rule.get("maximum", math.inf),
                    loc, "number outside bounds")

    check(value, root, path)


def scan(value, path):
    if isinstance(value, dict):
        for key, item in value.items():
            scan(key, path)
            scan(item, f"{path}.{key}")
    elif isinstance(value, list):
        for j, item in enumerate(value):
            scan(item, f"{path}[{j}]")
    elif isinstance(value, str):
        normalized = unicodedata.normalize("NFKC", value)
        match = BANNED.search("".join(c for c in normalized if unicodedata.category(c) != "Cf"))
        require(not match, path, "prohibited tool or workflow term")


def turns_for(key):
    return 3 if key in TRIPLES else 2 if key in EDITS else 1


def validate_submission(data):
    validate_schema(data, "submission")
    require(data["turn_id"] <= turns_for(data["task_id"]), "submission", "unknown turn")
    ledger = data["compute_ledger"]
    if data["turn_id"] == 1:
        require(not ledger["frames_reused_from_prev_turn"], "submission", "no previous turn")
    if ledger["dit_calls"] == 0:
        require(ledger["dit_pixel_fraction"] == 0, "submission", "pixel use without calls")


def validate_eval_report(data):
    validate_schema(data, "eval_report")
    require(data["turn_id"] <= turns_for(data["task_id"]), "report", "unknown turn")
    require((data["preservation_score"] is None) == (data["turn_id"] == 1),
            "report", "preservation applies only to revisions")
    for rows in (data["track1_results"], data["vlm_judge"]["ratings"]):
        require(len({r["id"] for r in rows}) == len(rows), "report", "duplicate result ID")
    if data["constraint_violations"] or data["vlm_judge"]["injection_suspected"]:
        require(not data["joint_pass"] and data["joint_score"] == 0, "report", "unapplied hard gate")


def validate_task(task):
    validate_schema(task, "task")
    key = task["task_id"]
    scan({k: v for k, v in task.items() if k != "hypothesis"}, key)
    require(key in IDS and task["domain"] == DOMAINS[key[:2]] and task["regime"] == REGIMES[key[0]],
            key, "domain or regime mismatch")
    require((key in SEEDS) == (task["evaluation_split"] == "seed"), key, "seed membership")
    demand = task["capability_demands"]
    expected = "graphic_clarity" if key[0] == "C" else "mixed" if key[:2] in ("B1", "B3") else "photoreal_organic"
    require(demand["presentation_target"] == expected, key, "incorrect presentation target")
    require(len(task["turns"]) == turns_for(key) == demand["edit_turns"]+1, key, "incorrect turn count")
    for name, profile in task["axis_weights"].items():
        require(math.isclose(math.fsum(profile.values()), 1, abs_tol=1e-9, rel_tol=0), key, "weights must sum to one")
        require((profile["preservation"] > 0) == (name == "edit_turn"), key, "invalid preservation weight")
        require(all(profile[k] > 0 for k in ("precision", "presentation", "temporal")), key, "missing active axis")
    physics = task.get("physics_ref")
    if physics and physics["type"] == "incline":
        require(physics["mu"] < math.tan(math.radians(physics["theta_deg"])), key, "incline cannot accelerate")
    for index, turn in enumerate(task["turns"], 1):
        path = f"{key}.turns[{index-1}]"
        require(turn["turn_id"] == index, path, "non-sequential turn")
        rubrics, checks = turn["rubrics"], turn["constraints"]
        for rows, field in ((rubrics, "id"), (checks, "id"), (rubrics, "question")):
            require(len({item[field].casefold() for item in rows}) == len(rows), path, f"duplicate {field}")
        dims = {r["dimension"] for r in rubrics}
        needed = {"temporal", "physics" if physics else "precision"}
        if expected != "graphic_clarity":
            needed.add("presentation_photoreal")
        if expected != "photoreal_organic":
            needed.add("presentation_graphic")
        if expected == "mixed" or index > 1:
            needed.add("seam")
        if index > 1:
            needed.add("preservation")
        require(needed <= dims, path, f"missing criteria {needed - dims}")
        types = {c["type"] for c in checks if c["authority"] == "hard"}
        require("motion" in types and ("physics" in types) == bool(physics), path, "missing motion or physics mismatch")
        if index > 1:
            require({"preservation", "edit"} <= types and turn["protected_invariants"]
                    and turn["edit_success_conditions"], path, "incomplete revision")
        for c in checks:
            spec = c["spec"]
            require(spec["first_frame"] <= spec["last_frame"], path, "invalid frame range")
            if "points_px" in spec:
                require(c["type"] == "geometry" and all(y < 480 for _, y in spec["points_px"]),
                        path, "invalid image landmark")
            if c["type"] == "preservation":
                require(index > 1 and spec.get("reference_turns") == list(range(1, index)),
                        path, "missing cumulative references")
            else:
                require("reference_turns" not in spec, path, "unexpected references")
    if key == "B2_01":
        locks = [(c["spec"]["first_frame"], c["spec"]["last_frame"], c["spec"].get("points_px"),
                  c["tolerance"]["absolute"]) for c in task["turns"][0]["constraints"] if c["type"] == "geometry"]
        corners = [[304, 120], [544, 120], [304, 360], [544, 360]]
        require(locks == [(0, 0, corners, 16), (80, 80, corners, 16)], key, "incorrect corner locks")


def validate_pairs(tasks, pairs):
    require(type(pairs) is list and len(pairs) == 10, "pairs", "expected ten pairs")
    seen, members = set(), set()
    scan(pairs, "pairs")
    fields = set("pair_id task_a task_b contrast_axis delta_description".split())
    for item in pairs:
        require(type(item) is dict and item.keys() == fields and
                all(type(v) is str and v.strip() for v in item.values()), "pairs", "bad pair contract")
        pid, a, b = item["pair_id"], item["task_a"], item["task_b"]
        require(pid not in seen and a != b and {a,b} <= tasks.keys() and not {a,b} & members,
                pid, "duplicate, overlapping or missing pair")
        seen.add(pid)
        members.update((a,b))
        left, right = tasks[a], tasks[b]
        for task in (left, right):
            require(task.get("contrast_pair_id") == pid == task["family_id"] and
                    task.get("contrast_variable") == item["contrast_axis"], pid, "broken pair link")
        for k in ("domain", "title", "evaluation_split", "video", "axis_weights", "physics_ref"):
            require(left.get(k) == right.get(k), pid, f"uncontrolled difference in {k}")
        one, two = left["turns"][0], right["turns"][0]
        require(one["rubrics"][:-1] == two["rubrics"][:-1], pid, "multiple criteria changed")
        before, after = [t["rubrics"][-1]["anchors"]["2"] for t in (one, two)]
        require(before != after and one["instruction"].endswith(before)
                and one["instruction"].removesuffix(before) + after == two["instruction"]
                and item["delta_description"] == before + " → " + after, pid, "unmatched contrast")
    require(members == {k for k, t in tasks.items() if "contrast_pair_id" in t}, "pairs", "orphan link")


def validate_manifest(path, tasks, order):
    lines = path.read_text(encoding="utf-8").splitlines()
    require(len(lines) == len(order), path, "incorrect record count")
    for n, (line, key) in enumerate(zip(lines, order), 1):
        row = loads(line)
        loc = f"{path.name}:{n}"
        scan(row, loc)
        task = tasks[key]
        # Independent allowlist so an accidental expansion of the exporter fails.
        safe = {k: task[k] for k in ("task_id", "regime", "domain", "title", "video")}
        safe["turns"] = [{k: t[k] for k in ("turn_id", "instruction", "allowed_changes", "protected_invariants")}
                         for t in task["turns"]]
        require(equal(row, safe), loc, f"{key} unsafe or inconsistent public record")


def validate_all(root=ROOT):
    for name in ("task", "submission", "eval_report"):
        schema(name)
    full, seed = Path(root)/"full", Path(root)/"seed"
    files = {f.name for f in full.iterdir()}
    require(files == {f"{k}.json" for k in IDS} | {"contrast_pairs.json", "manifest_public.jsonl"},
            full, "missing or extra release files")
    require({f.name for f in seed.iterdir()} == {"seed_index.json", "manifest_public.jsonl"},
            seed, "unexpected seed inventory")
    tasks, families, splits = {}, defaultdict(set), Counter()
    titles = defaultdict(set)
    for key in sorted(IDS):
        path = full / f"{key}.json"
        try:
            task = read(path)
            validate_task(task)
        except ValueError as e:
            raise ValidationError(f"{path}: {e}") from e
        require(task["task_id"] == key, key, "wrong filename")
        tasks[key] = task
        split = task["evaluation_split"]
        splits[split] += 1
        families[task["family_id"]].add(split)
        titles[task["title"].casefold()].add(task["family_id"])
    require(splits == Counter(seed=8, dev_opt=22, eval_heldout=30), "splits", str(splits))
    require(len(families) == 50 and all(len(s) == 1 for s in families.values()), "split", "family leakage")
    require(all(len(f) == 1 for f in titles.values()), "titles", "undeclared family")
    for prefix, size in SIZES.items():
        counts = Counter(t["evaluation_split"] for k, t in tasks.items() if k.startswith(prefix))
        require(counts["eval_heldout"] in {size//2, (size+1)//2} and counts["dev_opt"] >= 1,
                prefix, "unbalanced domain")
    pairs = read(full/"contrast_pairs.json")
    validate_pairs(tasks, pairs)
    validate_manifest(full/"manifest_public.jsonl", tasks, sorted(IDS))
    validate_manifest(seed/"manifest_public.jsonl", tasks, SEEDS)
    index = read(seed/"seed_index.json")
    scan(index, "seed index")
    require(equal(index, [dict(task_id=k, title=tasks[k]["title"], turn_count=turns_for(k))
                          for k in SEEDS]), "index", "seed index differs")
    # Pin the actual scenarios, quantitative references and split assignments too.
    expected, contrasts = catalog()
    for key, task in tasks.items():
        require(equal(task, expected[key]), key, "release differs from source catalog")
    require(equal(pairs, contrasts), "pairs", "release differs from source catalog")


def main():
    try:
        validate_all()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        return 1
    print("Validated 60 tasks / 73 turns, 10 pairs, 2 manifests and seed index. 0 errors, 0 warnings.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

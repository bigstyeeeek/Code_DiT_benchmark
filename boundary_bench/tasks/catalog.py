"""Read imported tasks. Only public projections and the seed index are generated."""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
SEEDS = "R1_01 R1_05 R2_01 R2_05 R3a_01 R3b_01 R3c_01 R3d_01".split()
SIZES = {"seed": 8, "v1": 60, "v1_full": 120}
AXES = ("precision", "presentation", "temporal", "seam", "preservation")


def _directory(split, root):
    if split not in SIZES:
        raise ValueError(f"Unknown split {split}")
    return root / split


def load_task(task_id, split=None, root=ROOT):
    from .validate import read
    if not re.fullmatch(r"R(?:1|2|3[a-d])_[0-9]{2}", task_id):
        raise ValueError(task_id)
    for name in ([split] if split is not None else ["v1_full", "v1"]):
        if name == "seed" and task_id not in SEEDS:
            break
        path = _directory("v1" if name == "seed" else name, root) / f"{task_id}.json"
        if path.is_file():
            task = read(path)
            if task.get("task_id") != task_id:
                raise ValueError(f"Filename mismatch {path}")
            return task
    raise KeyError(task_id)


def load_tasks(split="v1", root=ROOT):
    ids = SEEDS if split == "seed" else [p.stem for p in sorted(_directory(split, root).glob("R*.json"))]
    return {k: load_task(k, split, root) for k in ids}


def load_contrast_pairs(split="v1", root=ROOT):
    from .validate import read
    if split == "seed":
        return [p for p in load_contrast_pairs("v1", root)
                if {p["task_a"], p["task_b"]} <= set(SEEDS)]
    return read(_directory(split, root) / "contrast_pairs.json")["pairs"]


def load_asset_registry(root=ROOT):
    from .validate import read
    rows = read(root.parent / "assets/registry.json")["assets"]
    result = {a["asset_id"]: a for a in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate asset ID")
    return result


def load_public_manifest(split="seed", root=ROOT):
    from .validate import loads, validate_public
    path = _directory(split, root) / "manifest_public.jsonl"
    rows = [loads(line) for line in path.read_text("utf8").splitlines()]
    for row in rows:
        validate_public(row)
    if len({r["task_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate public task")
    return rows


def public(task, registry):
    row = {k: task[k] for k in ("task_id", "title", "video")}
    if task.get("asset_ids"):
        row["asset_ids"] = task["asset_ids"]
        row["assets"] = [{k: registry[key][k] for k in ("asset_id", "type", "path", "description")}
                         for key in row["asset_ids"]]
    row["turns"] = [{k: t[k] for k in ("turn_id", "instruction", "preserve") if k in t}
                    for t in task["turns"]]
    return row


def seed_index():
    return dict(source_split="v1", count=len(SEEDS), task_ids=SEEDS)


def build_catalog(root=ROOT):
    assets = load_asset_registry(root)
    return {split: [public(task, assets) for task in load_tasks(split, root).values()]
            for split in SIZES}


def write_catalog(root=ROOT):
    data = build_catalog(root)
    (root / "seed").mkdir(exist_ok=True)
    (root / "seed/seed_index.json").write_text(json.dumps(seed_index(), indent=2)+"\n", "utf8")
    for split, rows in data.items():
        lines = "".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows)
        (root / split / "manifest_public.jsonl").write_text(lines, "utf8")


def derive_task_eval_profile(task, turn_id=1):
    axes = task["axes"]
    realism = axes["realism_axes"]
    if task["regime"] == "R1_pure_code" or realism == ["clean_typography"]:
        target = "graphic_clarity"
    elif task["regime"] == "R2_pure_dit":
        target = "photoreal_organic"
    elif "clean_typography" in realism or "text_formula" in axes["precision_axes"]:
        target = "mixed"
    else:
        target = "photoreal_organic"
    turn = task["turns"][turn_id-1]
    # Task-level seam metrics on local edits refer to the composite after editing.
    seam = any(q["dimension"] == "seam" for q in turn["rubrics"]) or (
        bool(task["metrics"].get("seam")) and (turn_id > 1 or len(task["turns"]) == 1))
    weights = dict(precision=3, presentation=3, temporal=2, seam=2*int(seam),
                   preservation=2*int(turn_id > 1))
    total = sum(weights.values())
    return dict(presentation_target=target, axis_weights={k: v/total for k, v in weights.items()})

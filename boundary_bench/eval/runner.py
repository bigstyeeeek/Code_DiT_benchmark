"""Admission, blind scoring, then reattachment of generation accounting."""
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean
import subprocess

import numpy as np

from . import OUTPUT, trackers
from .ocr_eval import eval_ocr
from .preservation import eval_preservation, eval_cumulative_drift, reference_mask
from .scoring import score_turn
from .video_io import decode_video
from .vlm_judge import BoundaryVLMJudge, BudgetExceeded
from ..tasks.catalog import catalog, SEEDS
from ..tasks.validate import validate_submission, validate_eval_report, read

PROFILE = ("precision_score", "presentation_fitness", "photorealism_raw",
           "graphic_clarity_raw", "temporal_coherence", "preservation_score",
           "joint_score", "joint_pass")


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), "utf8")


def admit(folder):
    items = {}
    identities = set()
    for file in sorted(folder.rglob("*.json")):
        record = read(file)
        validate_submission(record)
        identities.add((record["system_id"], record["paradigm_tag"]))
        key = record["task_id"], record["turn_id"]
        if key in items:
            raise ValueError(f"Duplicate submission {key}")
        path = (file.parent / record["video_path"]).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError("Video must be inside submission directory")
        items[key] = record, path
    if len(identities) != 1:
        raise ValueError("Expected submissions from exactly one system")
    return identities.pop(), items


def summarize(reports, tasks):
    grouped = defaultdict(list)
    for row in reports:
        grouped[row["task_id"]].append(row)
    by_task = {}
    for key, rows in grouped.items():
        entry = {}
        for field in PROFILE:
            values = [r[field] for r in rows if r[field] is not None]
            entry[field] = min(values) if field.startswith("joint") else mean(values) if values else None
        by_task[key] = entry
    summary = {"tasks": by_task}
    for dimension in ("regime", "domain", "evaluation_split"):
        groups = defaultdict(list)
        for key in by_task:
            groups[tasks[key][dimension]].append(key)
        summary[dimension] = {}
        for group, keys in groups.items():
            metrics = dict(n=len(keys), passed=sum(by_task[k]["joint_pass"] for k in keys))
            for field in PROFILE:
                family = defaultdict(list)
                for key in keys:
                    if by_task[key][field] is not None:
                        family[tasks[key]["family_id"]].append(by_task[key][field])
                metrics[field] = mean(mean(v) for v in family.values()) if family else None
            summary[dimension][group] = metrics
    edits = [r for r in reports if r["turn_id"] > 1]
    summary["edits"] = dict(n=len(edits), passed=sum(r["joint_pass"] for r in edits),
                            valid_baselines=sum(rows[0]["joint_pass"] for rows in grouped.values() if len(rows)>1),
                            cumulative_drift=sum("cumulative_drift" in r["constraint_violations"] for r in edits))
    return summary


def _locked_masks(task, history, mask_dir):
    """Optional custodian masks are isolated from the evaluated submission."""
    masks, sources = [], []
    for n, before in enumerate(history, 2):
        path = Path(mask_dir)/f"{task['task_id']}_T{n}.npy" if mask_dir else None
        if path and path.exists():
            mask = np.load(path, allow_pickle=False)
            if mask.dtype != bool or mask.shape not in (before.shape[1:3], before.shape[:-1]):
                raise ValueError("Invalid authorized edit mask")
            source = "custodian"
        else:
            mask = reference_mask(before, task) if n == 2 else None
            source = "reference" if mask is not None else "no_exemption"
            if mask is None:
                mask = np.zeros(before.shape[1:3], bool)
        masks.append(mask)
        sources.append(source)
    return masks, sources


def _measure(task, turn, frames, history, mask_dir=None):
    signals = trackers.eval_temporal_signals(frames, task["capability_demands"]["motion_required"])
    if task["task_id"] == "D2_01":
        signals["flash_review"] = signals["has_abrupt_jump"]
        signals["has_abrupt_jump"] = False
    checks, preservation, ocr = [], None, None
    if history and all(x is not None for x in history):
        masks, sources = _locked_masks(task, history, mask_dir)
        if len(history) == 2:
            preservation = eval_cumulative_drift(*history, frames, *masks)
        else:
            preservation = eval_preservation(history[0], frames, masks[0])
        preservation["mask_source"] = sources[-1]
        preservation["history_masks"] = sources
    for check in turn["constraints"]:
        spec, tol = check["spec"], check["tolerance"]["absolute"]
        if check["type"] == "physics":
            ref = task["physics_ref"]
            row = getattr(trackers, "eval_"+ref["type"])(frames, ref, tol)
        elif "points_px" in spec:
            row = trackers.eval_anchor_points(frames, spec["first_frame"], spec["points_px"], tol)
        elif check["type"] == "preservation" and preservation:
            row = trackers.result("", preservation["passed"],
                                  f"Worst protected UCR {preservation['worst_frame_ucr']:.6f}, minimum 0.99")
        else:
            if check["type"] == "text" and ocr is None:
                ocr = eval_ocr(frames)
            continue
        checks.append(dict(row, id=check["id"]))
    if task["task_id"] == "C2_01":
        chart = trackers.eval_bar_chart_sanity(frames, task, turn)
        checks.append(dict(chart, authority="diagnostic" if chart["passed"] is None else "hard"))
    return dict(temporal=signals, preservation=preservation, checks=checks, ocr=ocr)


def review_checks(turn, measurements, vlm):
    """Keep sampled reviews distinct from automatic all-frame measurements."""
    rows = {x["id"]: x for x in measurements}
    ratings = {r["id"]: r for r in (vlm or {}).get("ratings", [])}
    mapping = {r["anchors"]["2"]: r["id"] for r in turn["rubrics"]}
    for check in turn["constraints"]:
        key = check["id"]
        if key in rows:
            continue
        rid = mapping[check["spec"]["target"]]
        rating = ratings.get(rid)
        if rating:
            rows[key] = dict(
                trackers.result(key, rating["rating"] >= 1,
                                f"Sampled visual review {rid} (rating={rating['rating']}/2) "
                                f"{rating.get('evidence_frames', [])}: "+rating["evidence"]),
                authority="diagnostic",
            )
        else:
            rows[key] = trackers.result(key, None, "No visual review available")
    return list(rows.values())


def judge_input(task):
    return {"capability_demands": {"presentation_target": task["capability_demands"]["presentation_target"]}}


def evaluate(submissions, out=None, split="seed", judge_mode="none", judge_model=None,
             judge=None, usd_budget=3., task_ids=None, generation_budget=None, mask_dir=None):
    folder = Path(submissions)
    if mask_dir and Path(mask_dir).resolve().is_relative_to(folder.resolve()):
        raise ValueError("Masks must be independent of submissions")
    (system, paradigm), items = admit(folder)
    out = Path(out or OUTPUT/"reports"/folder.name)
    if judge is None and judge_mode == "live":
        judge = BoundaryVLMJudge(model=judge_model, usd_budget=usd_budget)
    tasks, _ = catalog()
    keys = list(task_ids or (SEEDS if split == "seed" else tasks))
    random.Random(2026).shuffle(keys)
    reports, details, ledgers = [], {}, {}
    for key in keys:
        task = tasks[key]
        history, valid = [], True
        for turn in task["turns"]:
            n = turn["turn_id"]
            uid = f"{key}_T{n}"
            frames = vlm = None
            reasons = []
            info = dict(temporal={}, preservation=None, checks=[])
            if (key, n) not in items:
                reasons.append("missing_submission")
            else:
                record, path = items[key, n]
                ledger = ledgers[uid] = record["compute_ledger"]
                if generation_budget is not None and ledger["estimated_usd"] > generation_budget:
                    reasons.append("over_budget")
                try:
                    frames, meta = decode_video(path)
                except (ValueError, OSError, subprocess.CalledProcessError, ZeroDivisionError):
                    reasons.append("invalid_video")
            if frames is not None:
                info = _measure(task, turn, frames, history, mask_dir)
                info["sha256"] = meta["sha256"]
                if judge and (not history or history[-1] is not None):
                    try:
                        seed = 2026 if task["evaluation_split"] == "eval_heldout" else None
                        vlm = judge.judge(judge_input(task), turn, frames,
                                          history[-1] if history else None, seed=seed)
                    except BudgetExceeded:
                        reasons.append("judge_budget")
                    except ValueError:
                        reasons.append("invalid_judgment")
            if not vlm:
                reasons.append("missing_judgment")
            checks = review_checks(turn, info["checks"], vlm)
            report = score_turn(task, turn, vlm, checks, info["temporal"], info["preservation"],
                                valid, reasons)
            validate_eval_report(report)
            reports.append(report)
            details[uid] = dict(info, judgment=vlm)
            valid = valid and report["joint_pass"]
            history.append(frames)
    summary = summarize(reports, tasks)
    spend = judge.accounting() if judge else dict(spent_usd=0., calls=0, cache_hits=0)
    result = dict(system_id=system, paradigm_tag=paradigm, split=split, reports=reports,
                  details=details, compute_ledgers=ledgers, generation_budget=generation_budget,
                  summary=summary, vlm_spend=spend)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/"results.json", result)
    lines = [f"# {system} · {split}", "", f"Judge spend USD {spend['spent_usd']:.4f}", "",
             "| Group | Passed / tasks | Joint |", "|---|---:|---:|"]
    for group in ("regime", "domain", "evaluation_split"):
        for name, v in summary[group].items():
            lines.append(f"| {name} | {v['passed']} / {v['n']} | {v['joint_score']:.4f} |")
    if not judge:
        lines += ["", "Offline diagnostics only. Missing visual evidence blocks joint scores."]
    (out/"summary.md").write_text("\n".join(lines)+"\n", "utf8")
    return result

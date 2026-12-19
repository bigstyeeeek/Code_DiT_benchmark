"""Admission, blind scoring, then reattachment of generation accounting."""
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean
import subprocess

import numpy as np

from . import OUTPUT, trackers
from .ocr_eval import eval_text_targets
from .preservation import eval_preservation, eval_cumulative_drift
from .scoring import score_turn
from .video_io import decode_video
from .vlm_judge import BoundaryVLMJudge, BudgetExceeded
from ..tasks.catalog import load_tasks, derive_task_eval_profile
from ..tasks.validate import validate_submission, validate_eval_report, read

PROFILE = ("precision_score", "presentation_fitness", "photorealism_raw",
           "graphic_clarity_raw", "temporal_coherence", "seam_score", "preservation_score",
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
    for dimension in ("regime", "subtask"):
        groups = defaultdict(list)
        for key in by_task:
            groups[tasks[key][dimension]].append(key)
        summary[dimension] = {}
        for group, keys in groups.items():
            metrics = dict(n=len(keys), passed=sum(by_task[k]["joint_pass"] for k in keys))
            for field in PROFILE:
                values = [by_task[k][field] for k in keys if by_task[k][field] is not None]
                metrics[field] = mean(values) if values else None
            summary[dimension][group] = metrics
    edits = [r for r in reports if r["turn_id"] > 1]
    summary["edits"] = dict(n=len(edits), passed=sum(r["joint_pass"] for r in edits),
                            valid_baselines=sum(rows[0]["joint_pass"] for rows in grouped.values() if len(rows)>1),
                            cumulative_drift=sum("cumulative_drift" in r["constraint_violations"] for r in edits))
    return summary


def _locked_mask(task, n, frames, mask_dir):
    if mask_dir:
        path = Path(mask_dir)/f"{task['task_id']}_T{n}.npy"
        if path.exists():
            mask = np.load(path, allow_pickle=False)
            if mask.dtype != bool or mask.shape not in (frames.shape[1:3], frames.shape[:-1]):
                raise ValueError("Invalid authorized edit mask")
            return mask
    return None


def _measure(task, turn, frames, history, fps, mask_dir=None):
    signals = trackers.eval_temporal_signals(frames, fps)
    checks, preservation = [], None
    ref = task.get("physics_ref")
    n = turn["turn_id"]
    cues = next((c["spec"] for c in turn["constraints"] if c["type"] == "trajectory"), {})
    for check in turn["constraints"]:
        kind, spec = check["type"], check["spec"]
        tol = check.get("tolerance", {})
        if kind in ("physics_quantity", "trajectory") and ref:
            model = ref["model"]
            options = {"fps": fps, "tol": tol.get("rel", tol.get("rmse_norm", .15))}
            for field in ("color", "colors"):
                if field in spec or field in cues:
                    options[field] = spec.get(field, cues.get(field))
            function = "collision_1d" if model == "elastic_collision_1d" else model
            row = getattr(trackers, "eval_"+function)(frames, ref, **options)
        elif kind == "preserve_region" and n > 1 and history and history[-1] is not None:
            options = {k: spec[k] for k in ("psnr_min", "ucr_max") if k in spec}
            mask = _locked_mask(task, n, frames, mask_dir)
            if n >= 3 and history[0] is not None:
                earlier = [_locked_mask(task, j, frames, mask_dir) for j in range(2, n)]
                union = None
                if all(m is not None for m in earlier):
                    union = earlier[0]
                    for extra in earlier[1:]:
                        union = union | extra
                preservation = eval_cumulative_drift(history[0], history[-1], frames, union, mask, **options)
            else:
                preservation = eval_preservation(history[-1], frames, mask, **options)
            row = trackers.result(check["id"], preservation["passed"],
                                  f"Protected region {preservation['status']}, "
                                  f"retained {preservation['preservation_rate']:.5f}")
        elif kind == "text" and check["verifier"] == "ocr":
            row = eval_text_targets(frames, spec, tol)
        elif kind in ("count", "order", "timing") and "colors" in spec:
            row = trackers.eval_count_order_timing(frames, spec, fps)
        elif kind in ("trajectory", "position") and "waypoints" in spec:
            row = trackers.eval_waypoint_path(frames, spec, fps)
        else:
            continue
        authority = "diagnostic" if row.get("status") == "unsupported" else "hard"
        checks.append(dict(row, id=check["id"], authority=authority))
    return dict(temporal=signals, preservation=preservation, checks=checks)


def review_checks(turn, measurements, vlm):
    rows = {x["id"]: x for x in measurements}
    # Reference constraints have no one-to-one rubric mapping. Do not invent one.
    for check in turn["constraints"]:
        key = check["id"]
        if key not in rows:
            rows[key] = dict(trackers.result(key, None, "See sampled rubric evidence", "vlm_review"),
                             authority="diagnostic")
    return list(rows.values())


def judge_input(task, n=1):
    return dict(video=task["video"],
                presentation_target=derive_task_eval_profile(task, n)["presentation_target"])


def evaluate(submissions, out=None, split="seed", judge_mode="none", judge_model=None,
             judge=None, usd_budget=3., task_ids=None, generation_budget=None, mask_dir=None, judge_backend=None):
    folder = Path(submissions)
    if mask_dir and Path(mask_dir).resolve().is_relative_to(folder.resolve()):
        raise ValueError("Masks must be independent of submissions")
    (system, paradigm), items = admit(folder)
    out = Path(out or OUTPUT/"reports"/folder.name)
    if judge is None and judge_mode == "live":
        judge = BoundaryVLMJudge(backend=judge_backend, model=judge_model, usd_budget=usd_budget)
    tasks = load_tasks(split)
    keys = list(task_ids or tasks)
    if len(set(keys)) != len(keys) or set(keys)-tasks.keys():
        raise ValueError("Duplicate or out-of-split task filter")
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
                    video = task["video"]
                    frames, meta = decode_video(path, video["resolution"],
                                                round(video["duration_s"]*video["fps"]), fps=video["fps"])
                except (ValueError, OSError, subprocess.CalledProcessError, ZeroDivisionError):
                    reasons.append("invalid_video")
            if frames is not None:
                info = _measure(task, turn, frames, history, meta["fps"], mask_dir)
                info["sha256"] = meta["sha256"]
                if judge and (not history or history[-1] is not None):
                    try:
                        vlm = judge.judge(judge_input(task, n), turn, frames,
                                          history[-1] if history else None, seed=None)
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
            info["checks"] = checks
            reports.append(report)
            details[uid] = dict(info, judgment=vlm)
            if n == 1:
                valid = report["joint_score"] > 0.
            if len(history) > 1:
                history[-1] = None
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
    for group in ("regime", "subtask"):
        for name, v in summary[group].items():
            lines.append(f"| {name} | {v['passed']} / {v['n']} | {v['joint_score']:.4f} |")
    if not judge:
        lines += ["", "Offline diagnostics only. Missing visual evidence blocks joint scores."]
    (out/"summary.md").write_text("\n".join(lines)+"\n", "utf8")
    return result

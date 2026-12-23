"""Post-freeze comparisons. Equally weighted task aggregates, never pooled frames."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import random
from statistics import mean

import numpy as np
from scipy.stats import spearmanr

from .runner import PROFILE, admit, judge_input, review_checks, write_json
from .scoring import score_turn
from .video_io import decode_video
from .vlm_judge import BoundaryVLMJudge
from ..tasks.catalog import load_tasks, load_contrast_pairs
from ..tasks.validate import read

HEADERS = dict(precision_score="Precision", presentation_fitness="Presentation",
               photorealism_raw="Photoreal_raw", graphic_clarity_raw="Graphic_raw",
               temporal_coherence="Temporal", seam_score="Seam", preservation_score="Preservation",
               clip_text_score="CLIP-Text", clip_frame_consistency="CLIP-Frame",
               dino_subject_consistency="DINO-Subj", dino_preservation_similarity="DINO-Pres",
               dino_asset_fidelity="DINO-Asset", joint_score="Joint Score", joint_pass="Joint Pass")


def _fmt(x):
    return "—" if x is None else f"{x:.4f}"


def _table(lines, title, columns, rows):
    lines.extend(["", "## "+title, "", "| "+" | ".join(columns)+" |",
                  "|"+"---|"*len(columns)])
    for row in rows:
        lines.append("| "+" | ".join(map(str, row))+" |")


def _paired(a, b, tasks, regime):
    tasks_paired = defaultdict(list)
    for k in sorted(a.keys() & b.keys()):
        if tasks[k]["regime"] == regime:
            tasks_paired[k].append(a[k]["joint_score"]-b[k]["joint_score"])
    if not tasks_paired:
        return None
    d = np.array([mean(v) for v in tasks_paired.values()])
    draws = np.random.default_rng(2026).choice(d, (10000, len(d))).mean(1)
    return dict(delta=float(d.mean()), tasks_paired=len(d), ci95=np.quantile(draws, [.025, .975]).tolist())


def compare(dirs, out):
    runs = [read(Path(p)/"results.json") for p in dirs]
    ids = [r["system_id"] for r in runs]
    if len(runs)<2 or len(set(ids)) != len(ids):
        raise ValueError("Need at least two distinct systems")
    if len({r["split"] for r in runs}) != 1:
        raise ValueError("Different evaluation splits")
    tasks = load_tasks(runs[0]["split"])
    pairs = load_contrast_pairs(runs[0]["split"])
    by_system = {r["system_id"]: r["summary"]["tasks"] for r in runs}
    lines = ["# Capability Boundary Matrix", "", "Task score is the minimum across turns. Means weight tasks equally."]
    matrix = {}
    for group in ("regime", "subtask"):
        profile = matrix[group] = {r["system_id"]: r["summary"][group] for r in runs}
        rows = [[name, sys, f"{v['passed']}/{v['n']}", *(_fmt(v.get(k)) for k in PROFILE)]
                for name in sorted(set().union(*profile.values())) for sys in ids
                if (v := profile[sys].get(name))]
        _table(lines, group.title()+" × System",
               [group, "System", "Pass/N", *(HEADERS[k] for k in PROFILE)], rows)

    baselines = matrix["vision_baselines"] = {sys: {} for sys in ids}
    fields = ("clip_text_score", "clip_frame_consistency", "dino_subject_consistency")
    rows = []
    for name in sorted(set().union(*matrix["regime"].values())):
        for sys in ids:
            v = matrix["regime"][sys].get(name)
            if v is None:
                continue
            entry = {k: v.get(k) for k in fields}
            scores = [x for x in entry.values() if x is not None]
            entry.update(vision_mean=mean(scores) if scores else None,
                         joint_score=v["joint_score"], joint_pass=v["joint_pass"])
            baselines[sys][name] = entry
            rows.append([name, sys, *map(_fmt, entry.values())])
    _table(lines, "Off-the-Shelf Vision Baselines (CLIP / DINO) vs. Fused Law 1–3",
           ["Regime", "System", *(HEADERS[k] for k in fields), "Vision Mean", "Joint Score", "Joint Pass"], rows)
    lines.append("\nVision Mean averages the available three baseline columns. A dash means unavailable.")

    flips = matrix["contrast_pairs"] = []
    for pair in pairs:
        a, b = pair["task_a"], pair["task_b"]
        for sys, data in by_system.items():
            if a not in data or b not in data:
                continue
            deltas = {k: data[b][k]-data[a][k] for k in PROFILE
                      if data[b].get(k) is not None and data[a].get(k) is not None}
            flips.append(dict(task_a=a, task_b=b, flipped=data[a]["joint_pass"] != data[b]["joint_pass"],
                              pair=pair["pair_id"], axis=pair["flip_axis"], system=sys,
                              a=data[a]["joint_pass"], b=data[b]["joint_pass"], deltas=deltas))
    _table(lines, "Contrast-Pair Flip Table", ["Pair", "Axis", "System", "A", "B", "B − A"],
           [[f["pair"], f["axis"], f["system"], f["a"], f["b"], _fmt(f["deltas"]["joint_score"])]
            for f in flips])
    matrix["flip_counts"] = {s: dict(pass_to_fail=sum(f["a"] and not f["b"] for f in flips if f["system"]==s),
                                     fail_to_pass=sum(f["b"] and not f["a"] for f in flips if f["system"]==s))
                             for s in ids}
    contrast_diffs = matrix["contrast_system_deltas"] = []
    for left, right in combinations(flips, 2):
        if left["pair"] == right["pair"]:
            metrics = {k: left["deltas"][k]-right["deltas"][k] for k in left["deltas"]
                       if k in right["deltas"]}
            contrast_diffs.append(dict(pair=left["pair"], axis=left["axis"], left=left["system"],
                                       right=right["system"], deltas=metrics))
    _table(lines, "Differences in contrast effects",
           ["Pair", "Left", "Right", "Left (B − A) − Right (B − A)"],
           [[x["pair"], x["left"], x["right"], _fmt(x["deltas"]["joint_score"])] for x in contrast_diffs])
    paired = matrix["paired_deltas"] = []
    regimes = sorted({v["regime"] for v in tasks.values()})
    for a, b in combinations(ids, 2):
        for regime in regimes:
            diff = _paired(by_system[a], by_system[b], tasks, regime)
            if diff:
                paired.append(dict(a=a, b=b, regime=regime, **diff))
    _table(lines, "Paired task bootstrap", ["A", "B", "Regime", "Tasks", "A − B", "95% CI"],
           [[p["a"], p["b"], p["regime"], p["tasks_paired"], _fmt(p["delta"]),
             " to ".join(map(_fmt, p["ci95"]))] for p in paired])

    gaps = matrix["gaps"] = []
    groups = defaultdict(list)
    for r in runs:
        groups[r["paradigm_tag"]].append(r["system_id"])
    for a in groups["pure_code"]:
        for b in groups["pure_dit"]:
            for h in [s for s in ids if s not in groups["pure_code"]+groups["pure_dit"]] or [None]:
                scores = [by_system[s] for s in (a,b,h) if s]
                values = []
                for regime in regimes:
                    arms = scores if regime.startswith("R3") else scores[:2]
                    common = set.intersection(*(set(x) for x in arms))
                    fam = defaultdict(list)
                    for k in sorted(common):
                        if tasks[k]["regime"] == regime:
                            fam[k].append([v[k]["joint_score"] for v in arms])
                    values.append(np.mean([np.mean(v, axis=0) for v in fam.values()], axis=0).tolist()
                                  if fam else None)
                x, y, z = values
                gaps.append(dict(code=a, dit=b, hybrid=h,
                                 Delta_R1=x[0]-x[1] if x else None,
                                 Delta_R2=y[1]-y[0] if y else None,
                                 Delta_R3=z[2]-max(z[:2]) if h and z else None))
    _table(lines, "Paradigm Dominance & Synergy Gaps",
           ["Code", "DiT", "Hybrid", "Delta_R1", "Delta_R2", "Delta_R3"],
           [[g["code"], g["dit"], g["hybrid"] or "—", *(_fmt(g[f"Delta_R{i}"]) for i in (1,2,3))]
            for g in gaps])
    lines.append("\nR1 uses Code − DiT, R2 uses DiT − Code, R3 uses Hybrid − max(Code, DiT) on common tasks.")
    common = sorted(set.intersection(*(set(rows) for rows in by_system.values())))
    winners = {k: max(ids, key=lambda sys: by_system[sys][k]["joint_score"]) for k in common}
    oracle = matrix["routing_oracle"] = dict(
        tasks=len(common), choices=winners,
        joint_score=mean(by_system[sys][k]["joint_score"] for k, sys in winners.items()) if common else None)
    lines.extend(["", "## Dynamic Routing Oracle Upper Bound", "",
                  f"Mean per-task maximum over {len(common)} common tasks = {_fmt(oracle['joint_score'])}"])
    budgets = {r.get("generation_budget") for r in runs}
    matched = (len(budgets)==1 and None not in budgets and
               all(set(r["compute_ledgers"]) == set(runs[0]["compute_ledgers"]) and
                   len(r["compute_ledgers"]) == len(r["reports"]) and
                   all(x["estimated_usd"] <= r["generation_budget"] for x in r["compute_ledgers"].values())
                   for r in runs))
    ledger = matrix["ledger"] = {}
    for run in runs:
        rows = run["compute_ledgers"].values()
        cap = run.get("generation_budget")
        ledger[run["system_id"]] = dict(
            turns=len(rows), cap=cap,
            comparable=matched,
            **{k: sum(x[k] for x in rows) for k in ("estimated_usd","dit_calls","code_exec_count",
                                                    "retry_count","frames_reused_from_prev_turn")},
            mean_dit_fraction=mean(x["dit_pixel_fraction"] for x in rows) if rows else None)
    _table(lines, "Matched-Budget Compute Ledger",
           ["System", "Turns", "Cap", "Comparable", "USD", "DiT", "Code", "Retries", "Reused", "DiT fraction"],
           [[sys, *v.values()] for sys,v in ledger.items()])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/"boundary_matrix.json", matrix)
    (out/"boundary_matrix.md").write_text("\n".join(lines)+"\n", "utf8")
    return matrix


def agreement(first, second):
    if not first or len(first)!=len(second):
        raise ValueError("Expected aligned nonempty samples")
    x, y = [np.array([r["joint_score"] for r in rows]) for rows in (first,second)]
    a, b = [np.array([r["joint_pass"] for r in rows]) for rows in (first,second)]
    diffs = []
    for r, s in zip(first, second):
        if (r["task_id"],r["turn_id"]) != (s["task_id"],s["turn_id"]):
            raise ValueError("Mismatched turns")
        ratings = {item["id"]: item["rating"] for item in s["vlm_judge"]["ratings"]}
        diffs.extend(abs(row["rating"]-ratings[row["id"]]) for row in r["vlm_judge"]["ratings"])
    expected = a.mean()*b.mean()+(1-a.mean())*(1-b.mean())
    observed = float(np.mean(a==b))
    variable = np.ptp(x)>0 and np.ptp(y)>0
    axis_mae = {}
    for field in PROFILE:
        if field.startswith("joint"):
            continue
        errors = [abs(u[field]-v[field]) for u, v in zip(first, second)
                  if u.get(field) is not None and v.get(field) is not None]
        axis_mae[field] = mean(errors) if errors else None
    return dict(axis_mae=axis_mae, n=len(x), rubric_n=len(diffs), pearson_r=float(np.corrcoef(x,y)[0,1]) if variable else None,
                spearman_rho=float(spearmanr(x,y).statistic) if variable else None,
                mae=float(np.mean(abs(x-y))), rubric_exact=float(np.mean(np.array(diffs)==0)),
                rubric_within_1=float(np.mean(np.array(diffs)<=1)), pass_agreement=observed,
                cohen_kappa=float((observed-expected)/(1-expected)) if expected<1 else None)


def audit_judge(report_dir, submissions, out, sample_size=12, model=None,
                judge=None, seed=2026, usd_budget=3., judge_backend=None):
    run = read(Path(report_dir)/"results.json")
    identity, items = admit(Path(submissions))
    if identity[0] != run["system_id"]:
        raise ValueError("Mismatched system")
    tasks = load_tasks(run["split"])
    if not model and judge_backend in (None, "fal", "anthropic"):
        model = "anthropic/claude-opus-5.5"
    judge = judge or BoundaryVLMJudge(backend=judge_backend, model=model, usd_budget=usd_budget)
    groups = defaultdict(list)
    for r in run["reports"]:
        key, n = r["task_id"], r["turn_id"]
        if run["details"][f"{key}_T{n}"]["judgment"]:
            groups[tasks[key]["regime"], n>1].append(r)
    rng = random.Random(seed)
    for rows in groups.values():
        rng.shuffle(rows)
    primary, secondary = [], []
    while len(primary)<sample_size and any(groups.values()):
        for rows in groups.values():
            if not rows or len(primary)>=sample_size:
                continue
            row = rows.pop()
            key, n = row["task_id"], row["turn_id"]
            task = tasks[key]
            turn = task["turns"][n-1]
            info = run["details"][f"{key}_T{n}"]
            def locked(i):
                frames, meta = decode_video(items[key,i][1])
                if meta["sha256"] != run["details"][f"{key}_T{i}"]["sha256"]:
                    raise ValueError("Clip changed after scoring")
                return frames
            v = judge.judge(judge_input(task, n), turn, locked(n), locked(n-1) if n>1 else None,
                            seed=None)
            fixed = [p for p in row["constraint_violations"] if p in ("over_budget","turn1_baseline_failed")]
            second = score_turn(task, turn, v, review_checks(turn, info.get("raw_checks", info["checks"]), v),
                                info["temporal"], info["preservation"], violations=fixed, vision=info.get("vision"))
            primary.append(row)
            secondary.append(second)
    result = dict(metrics=agreement(primary, secondary), secondary=secondary, vlm_spend=judge.accounting())
    Path(out).mkdir(parents=True, exist_ok=True)
    write_json(Path(out)/"audit_judge.json", result)
    return result

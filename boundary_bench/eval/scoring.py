"""Law 2 / Law 3. Only the post-scoring ranking function receives costs."""
import math
from numbers import Real
from statistics import mean

from .vlm_judge import calibrate
from ..tasks.catalog import AXES, derive_task_eval_profile
from ..tasks.validate import is_fatal_violation, validate_eval_report


def score_turn(task, turn, vlm, track1_results=(), temporal=None, preservation=None,
               prev_turn_passed=True, violations=(), vision=None):
    n = turn["turn_id"]
    profile = derive_task_eval_profile(task, n)
    weights = profile["axis_weights"]
    active = [key for key in AXES if weights[key] > 0]
    target = profile["presentation_target"]
    data = calibrate(vlm or {}, target)
    temporal = temporal or {}
    vision = vision or {}
    dino_pres = vision.get("dino_preservation_similarity") if n > 1 else None
    if dino_pres is not None:
        dino_pres = float(dino_pres)
    problems = []
    hard_failures = []
    checks, ratings, failed, dimensions = [], [], [], {}
    for row in track1_results:
        if row.get("authority") == "diagnostic" and row["passed"] is None:
            # Unsupported measurements stay tri-state in details. No fabricated Boolean verdict.
            continue
        passed = row["passed"] is True
        checks.append(dict(id=row["id"], passed=passed, evidence=row["evidence"]))
        if not passed and row.get("authority") != "diagnostic":
            hard_failures.append(row["id"])
    observed = {row["id"]: row for row in data.get("ratings", [])}
    for rubric in turn["rubrics"]:
        key = rubric["id"]
        row = observed.get(key, {})
        if row.get("rating") not in (0, 1, 2) or not row.get("evidence", "").strip():
            problems.append("missing_evidence."+key)
            row = dict(rating=0, evidence="No verified judgment")
        value = row["rating"]
        evidence = row["evidence"]
        if row.get("evidence_frames"):
            evidence = f"Frames {row['evidence_frames']}: {evidence}"
        ratings.append(dict(id=key, rating=value, evidence=evidence))
        if value < 2:
            failed.append(key)
        if not value and rubric.get("mandatory", True):
            problems.append(key)
        dimensions.setdefault(rubric["dimension"], []).append(value/2)

    def axis(*names, default=1.):
        values = [x for name in names for x in dimensions.get(name, [])]
        return mean(values) if values else default

    for field in ("graphic_clarity_raw", "photorealism_raw", "temporal_coherence_raw"):
        if type(data.get(field)) not in (int, float) or not 0 <= data[field] <= 1:
            data[field] = 0.
            problems.append("missing_axis."+field)
    g, r = data["graphic_clarity_raw"], data["photorealism_raw"]
    fitness = {"graphic_clarity": g, "photoreal_organic": r, "mixed": min(g, r)}[target]
    coherence = data["temporal_coherence_raw"]
    if n == 1 and "preservation" in dimensions:
        coherence = mean([coherence, axis("preservation")])
    stability = vision.get("temporal_vision_score")
    drop = False
    if isinstance(stability, Real) and math.isfinite(stability) and 0 <= stability <= 1:
        # Conjunctive product (L * V) prevents high raw CLIP/DINO cosines (~0.99)
        # from rescuing a failing VLM temporal score while penalizing mid-clip drift.
        coherence = max(0., coherence) * stability
        drop = vision.get("vision_abrupt_subject_drop", False)
        if drop:
            coherence *= .75
    for flag in ("is_blank_or_corrupt", "is_frozen_static"):
        if temporal.get(flag):
            problems.append(flag)
            coherence = 0.
    if temporal.get("has_abrupt_jump"):
        coherence *= .5
    if data.get("injection_suspected"):
        problems.append("injection_suspected")
    retained = None
    if n > 1:
        if not prev_turn_passed:
            problems.append("turn1_baseline_failed")
        retained = vlm_pres = axis("preservation")
        if preservation is not None:
            p = preservation
            if p.get("noop_suspected"):
                problems.append("noop_edit")
            rate = p.get("preservation_rate", 1.-p.get("outside_mask_ucr", 0.))
            grace = False
            if dino_pres is not None:
                rate = math.sqrt(max(0., rate) * max(0., dino_pres))
                grace = (p.get("passed") is False and not p.get("noop_suspected")
                         and p.get("worst_frame_ucr", 1.) <= p.get("ucr_max", .08)
                         and p.get("outside_mask_psnr", 0.) >= 24.
                         and dino_pres >= .92 and vlm_pres >= .75)
                if dino_pres < .80:
                    problems.append("dino_preservation_drift")
                initial = vision.get("dino_initial_preservation_similarity")
                if n >= 3 and initial is not None and initial < .80:
                    problems.append("cumulative_drift")
            if grace:
                # Keep raw failures visible, but don't reapply the same PSNR gate by ID.
                region_ids = {c["id"] for c in turn["constraints"] if c["type"] == "preserve_region"}
                hard_failures = [key for key in hard_failures if key not in region_ids]
            elif p.get("passed") is False:
                problems.append("preservation")
            if p.get("cumulative_drift"):
                problems.append("cumulative_drift")
            retained = min(vlm_pres, rate)
        elif any(c["type"] == "preserve_region" for c in turn["constraints"]):
            problems.append("missing_preservation")
            retained = 0.
    if vision.get("clip_text_score") is not None and vision["clip_text_score"] < .30:
        problems.append("clip_semantic_mismatch")
    # No precision requirements means no precision deductions (e.g. acting).
    precision = axis("controllability", "physics")
    precision_t1_fails = sum(1 for c in turn["constraints"]
                             if c["id"] in hard_failures and c["type"] != "preserve_region")
    precision *= .65 ** precision_t1_fails
    scores = dict(precision=precision, presentation=fitness,
                  temporal=coherence, seam=axis("seam") if "seam" in dimensions else None,
                  preservation=retained)
    if "seam" in active and scores["seam"] is None:
        problems.append("missing_axis.seam")
        scores["seam"] = 0.
    bottleneck = min(active, key=scores.get)
    m = scores[bottleneck]

    def soft(values):
        return min(values[k] for k in active)*sum(weights[k]*values[k] for k in active)

    base = soft(scores)
    gaps = {k: 1-scores[k] if k in active else 0. for k in AXES}
    sensitivity = {k: max(0., soft({**scores, k: min(1., scores[k]+.1)})-base)
                   if k in active else 0. for k in AXES}
    # Share of total counterfactual gain for independent +0.1 interventions.
    total_gain = sum(sensitivity.values())
    if total_gain:
        sensitivity = {k: v/total_gain for k, v in sensitivity.items()}
    problems = list(dict.fromkeys([*violations, *hard_failures, *problems]))
    has_fatal = bool(data.get("injection_suspected")) or any(is_fatal_violation(p) for p in problems)
    joint = 0. if has_fatal else base * .60 ** len(problems)
    bad = [x["id"] for x in checks if not x["passed"]]
    evidence = [x["evidence"] for x in checks+ratings if x["id"] in bad+failed]
    diagnosis = f"Review {bottleneck} (gap {gaps[bottleneck]:.3f}). "
    clues = ["vision_abrupt_subject_drop"] if drop else []
    clues.extend(k for k in ("dino_preservation_drift", "clip_semantic_mismatch")
                 if k in problems and k not in problems[:3])
    diagnosis += " ".join(problems[:3]+clues+evidence[:3]) or "No detected violations."
    feedback = dict(bottleneck_axis=bottleneck, axis_gaps=gaps, score_sensitivity=sensitivity,
                    failed_rubrics=failed, failed_track1_checks=bad,
                    visual_style_detected=data.get("visual_style_detected", "unobserved"),
                    actionable_diagnosis=diagnosis)
    judge = dict(judge_id=data.get("judge_id", "unavailable"), ratings=ratings,
                 injection_suspected=data.get("injection_suspected", False))
    report = dict(task_id=task["task_id"], turn_id=n, precision_score=scores["precision"],
                  graphic_clarity_raw=g, photorealism_raw=r, presentation_fitness=fitness,
                  temporal_coherence=coherence, seam_score=scores["seam"], preservation_score=retained,
                  clip_text_score=vision.get("clip_text_score"),
                  clip_frame_consistency=vision.get("clip_frame_consistency"),
                  dino_subject_consistency=vision.get("dino_subject_consistency"),
                  dino_preservation_similarity=dino_pres, dino_asset_fidelity=vision.get("dino_asset_fidelity"),
                  constraint_violations=problems, track1_results=checks, vlm_judge=judge,
                  rsi_feedback=feedback, joint_score=joint,
                  joint_pass=not problems and m >= .70 and joint >= .65)
    validate_eval_report(report)
    return report


def lexicographic_rank_key(report, ledger=None):
    ledger = ledger or {"estimated_usd": 0., "retry_count": 0}
    failures = report["constraint_violations"]
    m = 1-max(report["rsi_feedback"]["axis_gaps"].values())
    has_fatal = bool(report["vlm_judge"]["injection_suspected"]) or any(
        is_fatal_violation(p) for p in failures)
    return (report["joint_pass"], not has_fatal, report["joint_score"], -len(failures), m,
            -ledger["estimated_usd"], -ledger["retry_count"])

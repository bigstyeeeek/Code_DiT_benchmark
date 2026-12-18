"""Law 2 / Law 3. Only the post-scoring ranking function receives costs."""
from statistics import mean

from .vlm_judge import calibrate
from ..tasks.catalog import AXES
from ..tasks.validate import validate_eval_report


def score_turn(task, turn, vlm, track1_results=(), temporal=None, preservation=None,
               prev_turn_passed=True, violations=()):
    n = turn["turn_id"]
    weights = task["axis_weights"]["single_turn" if n == 1 else "edit_turn"]
    active = [key for key in AXES if weights[key] > 0]
    target = task["capability_demands"]["presentation_target"]
    data = calibrate(vlm or {}, target)
    temporal = temporal or {}
    problems = list(violations)
    authority = {c["id"]: c["authority"] for c in turn["constraints"]}
    checks, ratings, failed, dimensions = [], [], [], {}
    for row in track1_results:
        passed = row["passed"] is True
        checks.append(dict(id=row["id"], passed=passed, evidence=row["evidence"]))
        if not passed and row.get("authority", authority.get(row["id"], "hard")) == "hard":
            problems.append(row["id"])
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
        if not value and rubric["mandatory"]:
            problems.append(key)
        dimensions.setdefault(rubric["dimension"], []).append(value/2)

    def axis(*names):
        values = [x for name in names for x in dimensions.get(name, [])]
        if not values:
            problems.append("missing_axis."+names[0])
            return 0.
        return mean(values)

    for field in ("graphic_clarity_raw", "photorealism_raw"):
        if field not in data or not 0 <= data[field] <= 1:
            data[field] = 0.
            problems.append("missing_axis."+field)
    g, r = data["graphic_clarity_raw"], data["photorealism_raw"]
    fitness = {"graphic_clarity": g, "photoreal_organic": r, "mixed": min(g, r)}[target]
    coherence = axis("temporal")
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
            problems.append("invalid_baseline")
        if not preservation:
            problems.append("missing_preservation")
        p = preservation or {}
        if p.get("noop_suspected"):
            problems.append("noop_edit")
        rate = p.get("worst_frame_ucr", p.get("outside_mask_ucr", 0.))
        if rate < .99 or p.get("passed") is False:
            problems.append("preservation")
        if p.get("cumulative_drift"):
            problems.append("cumulative_drift")
        retained = min(axis("preservation"), rate)
    scores = dict(precision=axis("precision", "physics"), presentation=fitness,
                  temporal=coherence, seam=axis("seam") if "seam" in active else None,
                  preservation=retained)
    bottleneck = min(active, key=scores.get)
    m = scores[bottleneck]

    def soft(values):
        return min(values[k] for k in active)*sum(weights[k]*values[k] for k in active)

    base = soft(scores)
    gaps = {k: 1-scores[k] if k in active else 0. for k in AXES}
    sensitivity = {k: max(0., soft({**scores, k: min(1., scores[k]+.05)})-base)
                   if k in active else 0. for k in AXES}
    problems = list(dict.fromkeys(problems))
    joint = 0. if problems else base
    bad = [x["id"] for x in checks if not x["passed"]]
    evidence = [x["evidence"] for x in checks+ratings if x["id"] in bad+failed]
    diagnosis = f"Review {bottleneck} (gap {gaps[bottleneck]:.3f}). "
    diagnosis += " ".join(problems[:3]+evidence[:3]) or "No detected violations."
    feedback = dict(bottleneck_axis=bottleneck, axis_gaps=gaps, score_sensitivity=sensitivity,
                    failed_rubrics=failed, failed_track1_checks=bad,
                    visual_style_detected=data.get("visual_style_detected", "unobserved"),
                    actionable_diagnosis=diagnosis)
    judge = dict(judge_id=data.get("judge_id", "unavailable"), ratings=ratings,
                 injection_suspected=data.get("injection_suspected", False))
    report = dict(task_id=task["task_id"], turn_id=n, precision_score=scores["precision"],
                  graphic_clarity_raw=g, photorealism_raw=r, presentation_fitness=fitness,
                  temporal_coherence=coherence, seam_score=scores["seam"], preservation_score=retained,
                  constraint_violations=problems, track1_results=checks, vlm_judge=judge,
                  rsi_feedback=feedback, joint_score=joint,
                  joint_pass=not problems and m >= .70-1e-9 and joint >= .64-1e-9)
    validate_eval_report(report)
    return report


def lexicographic_rank_key(report, ledger):
    failures = report["constraint_violations"]
    m = 1-max(report["rsi_feedback"]["axis_gaps"].values())
    return (report["joint_pass"], not failures, -len(failures), m, report["joint_score"],
            -ledger["estimated_usd"], -ledger["retry_count"])

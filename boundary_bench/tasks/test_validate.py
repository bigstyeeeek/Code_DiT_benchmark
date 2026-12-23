"""Negative controls for release validation. No writes to the release directories."""
from copy import deepcopy
import unittest

from . import validate as v
from .catalog import (
    SEEDS,
    derive_task_eval_profile,
    load_asset_registry,
    load_contrast_pairs,
    load_public_manifest,
    load_tasks,
    public,
)


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = load_asset_registry()
        cls.v1 = load_tasks("v1")
        cls.full = load_tasks("v1_full")
        cls.pairs_v1 = load_contrast_pairs("v1")
        cls.pairs_full = load_contrast_pairs("v1_full")

    def test_release(self):
        counts = v.validate_all()
        self.assertEqual(
            counts,
            {"assets": 12, "seed": 8, "v1_pairs": 8, "v1": 60, "v1_full_pairs": 16, "v1_full": 120},
        )
        self.assertEqual(len(SEEDS), 8)
        self.assertEqual(len(load_public_manifest("seed")), 8)
        self.assertEqual(len(load_public_manifest("v1")), 60)
        self.assertEqual(len(load_public_manifest("v1_full")), 120)

    def test_json_reader(self):
        for raw in ('{"x":1,"x":2}', "NaN", "Infinity", "1e999"):
            with self.subTest(raw=raw), self.assertRaises(v.ValidationError):
                v.loads(raw)

    def test_mutated_tasks(self):
        for key, path, bad in [
            ("R1_01", "task_id", "C1_01"),
            ("R1_01", "regime", "R4_other"),
            ("R1_01", "video.fps", 15),
            ("R1_01", "video.resolution", [0, 720]),
            ("R1_01", "axes.edit_turns", 2),
            ("R1_01", "turns.0.rubrics.0.dimension", "accuracy"),
            ("R1_01", "turns.0.constraints.0.verifier", "magic"),
            ("R3c_01", "turns.1.turn_id", 3),
            ("R3c_01", "asset_ids", ["A_nonexistent_asset"]),
            ("R3d_01", "physics_ref.model", "warp_drive"),
            ("R3d_01", "hypothesis.expected_best", ["X9"]),
            ("R2_01", "frontier_failure_analysis.expected_best_workflows", []),
        ]:
            with self.subTest(key=key, path=path):
                task = deepcopy(self.full[key])
                parent = task
                *segments, last = path.split(".")
                for segment in segments:
                    parent = parent[int(segment) if isinstance(parent, list) else segment]
                parent[int(last) if isinstance(parent, list) else last] = bad
                with self.assertRaises(v.ValidationError):
                    v.validate_task(task, self.assets)

    def test_missing_or_duplicate_requirements(self):
        task = deepcopy(self.full["R1_01"])
        task["turns"][0]["rubrics"] = task["turns"][0]["rubrics"][:4]
        with self.assertRaises(v.ValidationError):
            v.validate_task(task, self.assets)

        dup = deepcopy(self.full["R1_01"])
        dup["turns"][0]["rubrics"][1]["id"] = dup["turns"][0]["rubrics"][0]["id"]
        with self.assertRaises(v.ValidationError):
            v.validate_task(dup, self.assets)

    def test_public_projection_rejects_leakage(self):
        for extra in (
            "regime",
            "subtask",
            "axes",
            "metrics",
            "constraints",
            "rubrics",
            "physics_ref",
            "frontier_failure_analysis",
            "hypothesis",
            "expected_best_workflows",
        ):
            row = public(self.full["R3c_01"], self.assets)
            row[extra] = "leaked"
            with self.subTest(scope="top", extra=extra), self.assertRaises(v.ValidationError):
                v.validate_public(row)

            nested = public(self.full["R3c_01"], self.assets)
            nested["turns"][1][extra] = "leaked"
            with self.subTest(scope="turn", extra=extra), self.assertRaises(v.ValidationError):
                v.validate_public(nested)

    def test_pairs_and_assets_validation(self):
        bad_pairs = deepcopy(self.pairs_v1)
        bad_pairs[0]["task_b"] = "R3d_18"  # not in v1
        with self.assertRaises(v.ValidationError):
            v.validate_pairs(self.v1, bad_pairs, "v1")

        bad_assets = deepcopy(self.assets)
        bad_assets["A_svg_planetary_gear"]["sha256"] = "0" * 64
        with self.assertRaises(v.ValidationError):
            v.validate_assets(bad_assets)

    def test_eval_profile_derivation(self):
        p_code = derive_task_eval_profile(self.full["R1_01"], 1)
        self.assertEqual(p_code["presentation_target"], "graphic_clarity")
        self.assertAlmostEqual(sum(p_code["axis_weights"].values()), 1.0)
        self.assertEqual(p_code["axis_weights"]["preservation"], 0.0)

        p_dit = derive_task_eval_profile(self.full["R2_01"], 1)
        self.assertEqual(p_dit["presentation_target"], "photoreal_organic")
        self.assertEqual(p_dit["axis_weights"]["preservation"], 0.0)

        p_mixed = derive_task_eval_profile(self.full["R3a_01"], 1)
        self.assertEqual(p_mixed["presentation_target"], "mixed")
        self.assertGreater(p_mixed["axis_weights"]["seam"], 0.0)

        p_edit_t2 = derive_task_eval_profile(self.full["R3c_01"], 2)
        self.assertEqual(p_edit_t2["presentation_target"], "mixed")
        self.assertGreater(p_edit_t2["axis_weights"]["preservation"], 0.0)
        self.assertGreater(p_edit_t2["axis_weights"]["seam"], 0.0)

        p_phys = derive_task_eval_profile(self.full["R3d_01"], 1)
        self.assertEqual(p_phys["presentation_target"], "photoreal_organic")

    def test_submission(self):
        record = dict(
            task_id="R3c_01",
            turn_id=1,
            system_id="sys_a",
            paradigm_tag="opaque",
            video_path="R3c_01_T1.mp4",
            compute_ledger=dict(
                dit_calls=0,
                dit_pixel_fraction=0,
                frames_reused_from_prev_turn=0,
                code_exec_count=1,
                retry_count=0,
                estimated_usd=0.0,
                model_ids=[],
            ),
        )
        v.validate_submission(record)
        # Turn 2 may reuse > 81 frames (reference tasks run up to 288 frames @ 24 fps).
        turn2 = deepcopy(record)
        turn2["turn_id"] = 2
        turn2["compute_ledger"]["frames_reused_from_prev_turn"] = 120
        v.validate_submission(turn2)

        for name, bad in (
            ("retry_count", False),
            ("dit_pixel_fraction", 2),
            ("estimated_usd", -1),
            ("model_ids", [1]),
            ("frames_reused_from_prev_turn", 1),
        ):
            item = deepcopy(record)
            item["compute_ledger"][name] = bad
            with self.subTest(name=name), self.assertRaises(v.ValidationError):
                v.validate_submission(item)

        bad_id = deepcopy(record)
        bad_id["task_id"] = "C1_01"
        with self.assertRaises(v.ValidationError):
            v.validate_submission(bad_id)

    def test_report(self):
        axes = dict(precision=0, presentation=0, temporal=0, seam=0, preservation=0)
        report = dict(
            task_id="R1_01",
            turn_id=1,
            precision_score=1,
            presentation_fitness=1,
            photorealism_raw=0,
            graphic_clarity_raw=1,
            temporal_coherence=1,
            seam_score=None,
            preservation_score=None,
            constraint_violations=[],
            joint_score=1,
            joint_pass=True,
            track1_results=[],
            vlm_judge=dict(
                judge_id="codex_cli:gpt-6.3-astra",
                injection_suspected=False,
                ratings=[dict(id=f"r{n}", rating=2, evidence="frame 0") for n in range(1, 6)],
            ),
            rsi_feedback=dict(
                bottleneck_axis="precision",
                score_sensitivity=axes,
                axis_gaps=axes,
                failed_rubrics=[],
                failed_track1_checks=[],
                visual_style_detected="2d_vector_graphic",
                actionable_diagnosis="retain",
            ),
        )
        v.validate_eval_report(report)
        soft = dict(report, constraint_violations=["c1"], joint_pass=False, joint_score=.60)
        v.validate_eval_report(soft)
        for invalid in (dict(soft, joint_score=.601), dict(soft, joint_pass=True),
                        dict(soft, vlm_judge=dict(report["vlm_judge"], injection_suspected=True))):
            with self.assertRaises(v.ValidationError):
                v.validate_eval_report(invalid)
        for code in [*v.FATAL_VIOLATIONS, "missing_axis.seam", "missing_evidence.r1"]:
            self.assertTrue(v.is_fatal_violation(code))
            fatal = dict(soft, constraint_violations=[code])
            with self.assertRaises(v.ValidationError):
                v.validate_eval_report(fatal)
            v.validate_eval_report(dict(fatal, joint_score=0.))
        edit = dict(report, turn_id=2, preservation_score=.9)
        for field in ("clip_text_score", "clip_frame_consistency", "dino_subject_consistency",
                      "dino_preservation_similarity", "dino_asset_fidelity"):
            v.validate_eval_report(dict(report, **{field: None}))
            for value in (None, 0, .5, 1):
                v.validate_eval_report(dict(edit, **{field: value}))
            for value in (-.01, 1.01, "0.5", True, float("nan")):
                with self.subTest(field=field, value=value), self.assertRaises(v.ValidationError):
                    v.validate_eval_report(dict(edit, **{field: value}))
        for name, bad in (
            ("dino_preservation_similarity", .9),
            ("task_id", "C1_01"),
            ("joint_score", 1.1),
            ("joint_pass", 1),
            ("constraint_violations", ["fail"]),
            ("rsi_feedback", {}),
            ("paradigm_tag", "private"),
            ("preservation_score", 0.9),
        ):
            with self.subTest(name=name), self.assertRaises(v.ValidationError):
                v.validate_eval_report({**report, name: bad})


if __name__ == "__main__":
    unittest.main()

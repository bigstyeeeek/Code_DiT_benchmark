"""Offline contract, physics, preservation, VLM/Codex-CLI mock, and end-to-end tests."""
import base64
import copy
import io
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
from PIL import Image

from .baselines import hybrid_ref, pure_code, pure_dit
from .eval import ROOT, physics_gt as gt, trackers
from .eval.compare import agreement, audit_judge, compare
from .eval.ocr_eval import eval_ocr, eval_text_targets
from .eval.preservation import eval_cumulative_drift, eval_preservation
from .eval.runner import evaluate
from .eval.scoring import lexicographic_rank_key, score_turn
from .eval.video_io import (
    decode_video,
    encode_video,
    probe_video,
    render_contact_sheet,
    select_sample_indices,
)
from .eval.vlm_judge import (
    BoundaryVLMJudge,
    BudgetExceeded,
    SYSTEM,
    _codex_call,
    blind_prompt,
)
from .tasks.catalog import (
    derive_task_eval_profile,
    load_asset_registry,
    load_contrast_pairs,
    load_public_manifest,
    load_tasks,
    public,
)
from .tasks.validate import (
    read,
    validate_all,
    validate_eval_report,
    validate_public,
    validate_submission,
    validate_task,
)

TASKS_V1 = load_tasks("v1")
TASKS_FULL = load_tasks("v1_full")
ASSETS = load_asset_registry()


def packet(turn, indices=None, **updates):
    idx = indices or [0]
    base = dict(
        observed_transcriptions=[],
        visual_style_detected="photorealistic_live_action",
        graphic_clarity_raw=1.0,
        photorealism_raw=1.0,
        temporal_coherence_raw=1.0,
        injection_suspected=False,
        ratings=[
            dict(
                id=r["id"],
                rating=2,
                evidence_frames=[idx[0], idx[-1]] if len(idx) > 1 else [idx[0]],
                evidence="Visible subject satisfies criterion across sampled frames.",
            )
            for r in turn["rubrics"]
        ],
    )
    return {**base, **updates}


def fake_call(prompt, images):
    parsed = json.loads(prompt)
    return json.dumps(packet({"rubrics": parsed["criteria"]}, parsed["indices"])), 0.02


def png(uri):
    return np.array(Image.open(io.BytesIO(base64.b64decode(uri.split(",")[1]))))


class Offline(unittest.TestCase):
    def setUp(self):
        block = patch("socket.socket.connect", side_effect=AssertionError("network forbidden"))
        block.start()
        self.addCleanup(block.stop)
        self.tmp = ROOT / ("test-" + uuid4().hex)
        self.tmp.mkdir()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)


class CatalogAndManifests(Offline):
    def test_release_and_zero_leakage_manifests(self):
        counts = validate_all()
        self.assertEqual(
            counts,
            {"assets": 12, "seed": 8, "v1_pairs": 8, "v1": 60, "v1_full_pairs": 16, "v1_full": 120},
        )
        self.assertEqual(len(load_contrast_pairs("v1")), 8)
        self.assertEqual(len(load_contrast_pairs("v1_full")), 16)

        forbidden_keys = {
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
            "why_pure_code_fails",
            "why_pure_dit_fails",
        }
        for split in ("seed", "v1", "v1_full"):
            rows = load_public_manifest(split)
            for row in rows:
                validate_public(row)
                self.assertTrue(forbidden_keys.isdisjoint(row.keys()))
                for turn in row["turns"]:
                    self.assertTrue(forbidden_keys.isdisjoint(turn.keys()))

        for task in TASKS_FULL.values():
            validate_task(task, ASSETS)
            validate_public(public(task, ASSETS))
            for turn in task["turns"]:
                prompt = blind_prompt(turn, [0, 10], tuple(task["video"]["resolution"]), task["video"]["fps"])
                for leak in ("frontier_failure_analysis", "expected_best_workflows", "paradigm_tag", "system_id", task["regime"], task["subtask"]):
                    self.assertNotIn(leak, prompt)

    def test_optional_ocr_graceful_fallback(self):
        with patch("boundary_bench.eval.ocr_eval._engine", return_value=None):
            res = eval_ocr([])
            self.assertEqual(res["status"], "unsupported")
            self.assertIsNone(res["passed"])
            res_t = eval_text_targets([], {"strings": ["HELLO"]}, {"cer_max": 0.05})
            self.assertEqual(res_t["status"], "unsupported")
            self.assertIsNone(res_t["passed"])

    def test_baselines_dry_run_defaults_to_minimax_h3(self):
        with patch.object(pure_dit, "make_client", side_effect=AssertionError):
            plan_h3 = pure_dit.run(self.tmp, dry_run=True, split="seed")
            self.assertEqual(len(plan_h3), 9)  # 8 seed tasks, R3c_01 has 2 turns
            self.assertEqual(sum(x["estimated_usd"] for x in plan_h3), 0.0)
            self.assertTrue(all(x["model"] == pure_dit.H3 for x in plan_h3))

            plan_fal = pure_dit.run(self.tmp, dry_run=True, split="seed", backend="fal")
            self.assertEqual(len(plan_fal), 9)
            self.assertAlmostEqual(sum(x["estimated_usd"] for x in plan_fal), 0.45)
            self.assertTrue(all(x["model"] == pure_dit.WAN for x in plan_fal))

        with patch.object(hybrid_ref, "make_client", side_effect=AssertionError):
            plan_hyb = hybrid_ref.run(self.tmp, dry_run=True, split="seed")
            self.assertEqual(len(plan_hyb), 9)
            self.assertEqual(sum(x["estimated_usd"] for x in plan_hyb), 0.0)

        client = Mock()
        client.t2v.return_value.usd_cost = 0.0
        client.t2v.return_value.local_path = "dummy.mp4"
        with patch.object(pure_dit, "decode_video", return_value=(None, {})):
            _, model, cost = pure_dit.generate(
                client, "clip", "minimax_h3", {"duration_s": 5, "fps": 24, "resolution": [1280, 720]}
            )
            self.assertEqual(model, pure_dit.H3)
            self.assertEqual(cost, 0.0)
        client.t2v.assert_called_once_with(
            "clip",
            endpoint=pure_dit.H3,
            extra_args={"width": 1280, "height": 720, "frames": 120, "fps": 24},
        )


class PhysicsTrackersAndPreservation(Offline):
    def test_all_five_physics_ground_truths_and_corpus_refs(self):
        t = np.arange(120) / 24.0
        inc = gt.incline(theta_deg=30, mu=0.0, g=9.81, length_m=2.0, t=t)
        self.assertAlmostEqual(inc["a"], 4.905, places=4)
        self.assertAlmostEqual(inc["t_end"], np.sqrt(4.0 / 4.905), places=4)

        proj = gt.projectile(v0=6.0, angle_deg=45, g=9.81, h0=0.0, t=t)
        self.assertAlmostEqual(proj["apex"], (6.0 * np.sin(np.pi / 4)) ** 2 / (2 * 9.81), places=4)
        self.assertAlmostEqual(proj["range"], 36.0 / 9.81, places=4)

        pend = gt.pendulum(length_m=1.0, theta0_deg=10.0, g=9.81, t=t)
        self.assertAlmostEqual(pend["period"], 2.01, delta=0.02)

        col_eq = gt.elastic_collision_1d(m1=0.17, m2=0.17, v1=2.0, v2=0.0, x1=0.2, x2=1.4, radius=0.03, t=t)
        self.assertAlmostEqual(col_eq["v1_after"], 0.0, places=6)
        self.assertAlmostEqual(col_eq["v2_after"], 2.0, places=6)

        col_uneq = gt.elastic_collision_1d(m1=0.3, m2=0.15, v1=2.4, v2=0.0, x1=0.25, x2=1.2, radius=0.03, t=t)
        self.assertAlmostEqual(col_uneq["v1_after"], 0.8, places=6)
        self.assertAlmostEqual(col_uneq["v2_after"], 3.2, places=6)

        bnc = gt.bounce(h0_m=1.8, e=0.75, g=9.81, t=t)
        self.assertAlmostEqual(bnc["rebound_ratio"], 0.5625, places=6)
        self.assertAlmostEqual(bnc["first_drop_time"], np.sqrt(3.6 / 9.81), places=4)

        for task in TASKS_FULL.values():
            if "physics_ref" in task:
                solved = gt.solve(task["physics_ref"], t)
                self.assertIn("t", solved)
                self.assertTrue(np.isfinite(solved["t"]).all())

    def test_synthetic_trackers_all_five_models(self):
        fps = 24
        h, w = 360, 640

        def draw_dot(frame, cx, cy, rgb, r=10):
            x0, x1 = max(0, int(round(cx)) - r), min(w, int(round(cx)) + r + 1)
            y0, y1 = max(0, int(round(cy)) - r), min(h, int(round(cy)) + r + 1)
            frame[y0:y1, x0:x1] = rgb

        # 1) Incline: accelerating passes, constant speed fails
        inc_ref = TASKS_V1["R3d_01"]["physics_ref"]
        n_inc = 72
        t_inc = np.arange(n_inc) / fps
        sol_inc = gt.incline(**inc_ref["params"], t=t_inc)
        angle = np.deg2rad(30)
        good_inc = np.full((n_inc, h, w, 3), 240, np.uint8)
        bad_inc = np.full((n_inc, h, w, 3), 240, np.uint8)
        for i in range(n_inc):
            s_good = sol_inc["s"][i] * 180.0
            draw_dot(good_inc[i], 80 + s_good * np.cos(angle), 60 + s_good * np.sin(angle), (235, 30, 30))
            s_const = min(2.0, 2.0 * t_inc[i] / sol_inc["t_end"]) * 180.0
            draw_dot(bad_inc[i], 80 + s_const * np.cos(angle), 60 + s_const * np.sin(angle), (235, 30, 30))
        self.assertTrue(trackers.eval_incline(good_inc, inc_ref, fps=fps, color="red")["passed"])
        self.assertFalse(trackers.eval_incline(bad_inc, inc_ref, fps=fps, color="red")["passed"])

        # 2) Projectile
        proj_ref = TASKS_V1["R3d_02"]["physics_ref"]
        n_proj = 72
        t_proj = np.arange(n_proj) / fps
        sol_proj = gt.projectile(**proj_ref["params"], t=t_proj)
        proj_frames = np.full((n_proj, h, w, 3), 240, np.uint8)
        for i in range(n_proj):
            draw_dot(proj_frames[i], 60 + sol_proj["x"][i] * 120.0, 300 - sol_proj["y"][i] * 120.0, (235, 30, 30))
        self.assertTrue(trackers.eval_projectile(proj_frames, proj_ref, fps=fps, color="red")["passed"])

        # 3) Pendulum (dark bob on light background)
        pend_ref = TASKS_V1["R3c_05"]["physics_ref"]
        n_pend = 144  # 6s @ 24fps (~3 periods)
        t_pend = np.arange(n_pend) / fps
        sol_pend = gt.pendulum(**pend_ref["params"], t=t_pend)
        pend_frames = np.full((n_pend, h, w, 3), 245, np.uint8)
        for i in range(n_pend):
            cx = 320 + 200 * np.sin(sol_pend["theta"][i])
            cy = 40 + 200 * np.cos(sol_pend["theta"][i])
            draw_dot(pend_frames[i], cx, cy, (20, 20, 20))
        self.assertTrue(trackers.eval_pendulum(pend_frames, pend_ref, fps=fps, color="dark_on_light")["passed"])

        # 4) Elastic 1D collision (both equal-mass R3d_03 and unequal-mass R3d_09)
        for tid in ("R3d_03", "R3d_09"):
            col_ref = TASKS_FULL[tid]["physics_ref"]
            n_col = 72
            t_col = np.arange(n_col) / fps
            sol_col = gt.elastic_collision_1d(**col_ref["params"], t=t_col)
            col_frames = np.full((n_col, h, w, 3), 240, np.uint8)
            for i in range(n_col):
                draw_dot(col_frames[i], 40 + sol_col["x1"][i] * 120.0, 180, (235, 30, 30))
                draw_dot(col_frames[i], 40 + sol_col["x2"][i] * 120.0, 180, (30, 60, 235))
            res = trackers.eval_collision_1d(col_frames, col_ref, fps=fps, colors=("red", "blue"))
            self.assertTrue(res["passed"], f"{tid}: {res}")

        # 5) Bounce
        bnc_ref = TASKS_V1["R3d_05"]["physics_ref"]
        n_bnc = 96
        t_bnc = np.arange(n_bnc) / fps
        sol_bnc = gt.bounce(**bnc_ref["params"], t=t_bnc)
        bnc_frames = np.full((n_bnc, h, w, 3), 240, np.uint8)
        for i in range(n_bnc):
            draw_dot(bnc_frames[i], 320, 320 - sol_bnc["y"][i] * 140.0, (25, 200, 40))
        self.assertTrue(trackers.eval_bounce(bnc_frames, bnc_ref, fps=fps, color="green")["passed"])

        # 6) Count/order/timing & waypoints
        ev_frames = np.full((48, h, w, 3), 20, np.uint8)
        for i in range(48):
            if i >= 6:
                draw_dot(ev_frames[i], 120, 180, (235, 30, 30))
            if i >= 18:
                draw_dot(ev_frames[i], 320, 180, (30, 210, 40))
            if i >= 30:
                draw_dot(ev_frames[i], 520, 180, (30, 70, 235))
        ev = trackers.eval_count_order_timing(
            ev_frames,
            {"colors": ["red", "green", "blue"], "times_s": [0.25, 0.75, 1.25], "tolerance_s": 0.1},
            fps=fps,
        )
        self.assertTrue(ev["passed"], ev)

        wp = trackers.eval_waypoint_path(
            ev_frames,
            {"color": "red", "waypoints": [[0.5, 120 / w, 180 / h], [1.0, 120 / w, 180 / h]], "tolerance": 0.05},
            fps=fps,
        )
        self.assertTrue(wp["passed"], wp)

    def test_temporal_freeze_and_blank_detection(self):
        frames = np.zeros((72, 64, 64, 3), np.uint8)
        frames[:, 12:30] = 150
        frames[0, :, ::2] = 100
        frames[-1, :, ::2] = 200
        signals = trackers.eval_temporal_signals(frames, fps=24)
        self.assertTrue(signals["is_frozen_static"])
        self.assertGreaterEqual(signals["max_static_run"], 68)
        turn = TASKS_V1["R1_01"]["turns"][0]
        r = score_turn(TASKS_V1["R1_01"], turn, packet(turn), temporal=signals)
        self.assertEqual(r["joint_score"], 0.0)
        self.assertIn("is_frozen_static", r["constraint_violations"])

        frames[35] = 0
        self.assertEqual(trackers.eval_temporal_signals(frames, fps=24)["blank_frames"], [35])

    def test_preservation_noop_and_cumulative_drift(self):
        a = np.zeros((4, 64, 64, 3), np.uint8)
        b = a + 4
        b[:, 10:20, 10:20] = 180
        c = b + 4
        c[:, 40:50, 40:50] = 200
        self.assertTrue(eval_preservation(a, b)["passed"])
        self.assertTrue(eval_preservation(b, c)["passed"])
        noop = eval_preservation(b, b)
        self.assertTrue(noop["noop_suspected"])
        self.assertFalse(noop["passed"])
        self.assertFalse(eval_preservation(a, a + 40)["passed"])
        # Gradual +4 then +4 drift passes each step (4 < 0.05*255) yet fails Turn 1->3 cumulative check?
        # Use +8 per turn: 8 <= 12.75 passes per-step, 16 > 12.75 trips Turn 1->3 cumulative drift.
        b2 = a + 8
        b2[:, 10:20, 10:20] = 180
        c2 = b2 + 8
        c2[:, 40:50, 40:50] = 200
        self.assertTrue(eval_preservation(a, b2)["passed"])
        self.assertTrue(eval_preservation(b2, c2)["passed"])
        self.assertTrue(eval_cumulative_drift(a, b2, c2)["cumulative_drift"])
        mask1 = np.zeros((64, 64), bool)
        mask2 = np.zeros((64, 64), bool)
        mask1[10:20, 10:20] = True
        mask2[40:50, 40:50] = True
        self.assertTrue(eval_cumulative_drift(a, b2, c2, mask1, mask2)["cumulative_drift"])

    def test_video_io_strict_vs_normalize_and_contact_sheet(self):
        path = self.tmp / "short.mp4"
        encode_video(path, [Image.new("RGB", (64, 48), c) for c in ("red", "green", "blue")], (64, 48), 24)
        meta = probe_video(path)
        self.assertEqual((meta["width"], meta["height"], meta["frames"], meta["fps"]), (64, 48, 3, 24.0))
        with self.assertRaises(ValueError):
            decode_video(path, target_size=(128, 72), target_frames=6, fps=24)
        frames, _ = decode_video(path, target_size=(80, 60), target_frames=5, normalize=True)
        self.assertEqual(frames.shape, (5, 60, 80, 3))
        sheet = render_contact_sheet(frames, indices=[0, 2, 4], fps=24)
        self.assertEqual(sheet.size, (160, 2 * (60 + 36)))


class UnifiedLawScoring(Offline):
    def test_decoupled_presentation_targets_and_rsi_sensitivity(self):
        cases = [
            ("R1_01", 0.85, "graphic_clarity"),
            ("R2_01", 0.72, "photoreal_organic"),
            ("R3a_01", 0.72, "mixed"),  # min(0.85, 0.72)
        ]
        for key, expected_fitness, expected_target in cases:
            task = TASKS_V1[key]
            turn = task["turns"][0]
            profile = derive_task_eval_profile(task, 1)
            self.assertEqual(profile["presentation_target"], expected_target)
            r = score_turn(task, turn, packet(turn, graphic_clarity_raw=0.85, photorealism_raw=0.72))
            self.assertEqual(r["presentation_fitness"], expected_fitness)
            w_p = profile["axis_weights"]["presentation"]
            self.assertAlmostEqual(r["joint_score"], expected_fitness * (1.0 - w_p + w_p * expected_fitness))
            fb = r["rsi_feedback"]
            self.assertEqual(fb["bottleneck_axis"], "presentation")
            self.assertAlmostEqual(fb["score_sensitivity"]["presentation"], 1.0)
            self.assertEqual(fb["score_sensitivity"]["preservation"], 0.0)
            validate_eval_report(r)

    def test_turn1_preservation_rubric_maps_to_temporal_coherence(self):
        # R2_01 turn 1 has rubric r5 with dimension="preservation" (within-turn stability).
        task = TASKS_V1["R2_01"]
        turn = task["turns"][0]
        self.assertTrue(any(r["dimension"] == "preservation" for r in turn["rubrics"]))
        p = packet(turn, temporal_coherence_raw=1.0)
        for row in p["ratings"]:
            if row["id"] == "r5":
                row["rating"] = 1
        r = score_turn(task, turn, p)
        self.assertIsNone(r["preservation_score"])
        self.assertNotIn("missing_preservation", r["constraint_violations"])
        # Mean of temporal_coherence_raw (1.0) and r5 (0.5) == 0.75
        self.assertAlmostEqual(r["temporal_coherence"], 0.75)
        self.assertTrue(r["joint_pass"])
        validate_eval_report(r)

    def test_2d_vector_clamp_is_system_blind(self):
        for key, expected_fitness, should_pass in [("R1_01", 1.0, True), ("R2_01", 0.20, False), ("R3a_01", 0.20, False)]:
            task = TASKS_V1[key]
            turn = task["turns"][0]
            r = score_turn(task, turn, packet(turn, visual_style_detected="2d_vector_graphic"))
            self.assertEqual(r["presentation_fitness"], expected_fitness)
            self.assertEqual(r["joint_pass"], should_pass)

    def test_hard_blocks_partial_credit_and_lexicographic_rank(self):
        task = TASKS_V1["R3d_01"]
        turn = task["turns"][0]
        p = packet(turn)
        clean = score_turn(task, turn, p)
        hard_t1 = score_turn(task, turn, p, [trackers.result("c1", False, "Acceleration off")])
        diag_t1 = score_turn(task, turn, p, [dict(trackers.result("c2", False, "Diagnostic only"), authority="diagnostic")])
        inject = score_turn(task, turn, dict(p, injection_suspected=True))
        p_zero = copy.deepcopy(p)
        p_zero["ratings"][0]["rating"] = 0
        zero_rubric = score_turn(task, turn, p_zero)
        p_partial = copy.deepcopy(p)
        p_partial["ratings"][0]["rating"] = 1
        partial = score_turn(task, turn, p_partial)

        ledger = dict(estimated_usd=0.1, retry_count=0)
        for bad in (hard_t1, inject, zero_rubric):
            self.assertEqual(bad["joint_score"], 0.0)
            self.assertFalse(bad["joint_pass"])
            self.assertGreater(lexicographic_rank_key(clean, ledger), lexicographic_rank_key(bad, ledger))
        self.assertLess(
            lexicographic_rank_key(clean, ledger),
            lexicographic_rank_key(clean, dict(ledger, estimated_usd=0.0)),
        )
        # Diagnostic check and rating==1 do not hard-zero
        self.assertGreater(diag_t1["joint_score"], 0.0)
        self.assertGreater(partial["joint_score"], 0.0)
        self.assertEqual(partial["constraint_violations"], [])
        self.assertEqual(agreement([clean, hard_t1], [clean, hard_t1])["cohen_kappa"], 1.0)

    def test_turn2_preservation_baseline_gating_and_noop(self):
        task = TASKS_V1["R3c_01"]
        turn2 = task["turns"][1]
        for valid, noop in [(True, False), (False, False), (True, True)]:
            r = score_turn(
                task,
                turn2,
                packet(turn2),
                prev_turn_passed=valid,
                preservation=dict(preservation_rate=0.98, noop_suspected=noop, passed=not noop),
            )
            self.assertEqual(r["preservation_score"], 0.98)
            self.assertEqual(r["joint_pass"], valid and not noop)
            validate_eval_report(r)


class JudgeAndCodexCLIMocks(Offline):
    def setUp(self):
        super().setUp()
        self.frames = np.zeros((72, 64, 128, 3), np.uint8)
        self.judge = BoundaryVLMJudge(cache_dir=self.tmp / "cache", backend="fal")
        self.task = TASKS_V1["R3c_01"]

    def test_sampling_canvas_dimensions_and_paired_frames(self):
        self.assertEqual(len(select_sample_indices(120, k=8)), 8)
        a = select_sample_indices(120, k=8, seed=42, jitter=True)
        self.assertEqual(a, select_sample_indices(120, k=8, seed=42, jitter=True))
        self.assertEqual((len(set(a)), a[0], a[-1]), (8, 0, 119))

        before = self.frames + 120
        turn2 = self.task["turns"][1]
        with patch.object(self.judge, "_call", side_effect=fake_call) as provider:
            self.judge.judge(self.task, turn2, self.frames, before)
            prompt, images = provider.call_args.args
            payload = json.loads(prompt)
            # Canvas must show true (W, H) = 128x64, NOT (H, N) = 64x72.
            self.assertIn("128x64", payload["canvas"])
            self.assertEqual(len(payload["indices"]), 6)
            self.assertIn("BEFORE/AFTER", prompt)
            self.assertEqual(len(images), 12)
            np.testing.assert_array_equal(png(images[0])[36:], before[0])
            np.testing.assert_array_equal(png(images[1])[36:], self.frames[0])
            self.assertFalse(np.array_equal(png(images[0])[:36], png(images[1])[:36]))
            # Modifying BEFORE invalidates cache key
            self.judge.judge(self.task, turn2, self.frames, before + 1)
            self.assertEqual(provider.call_count, 2)

    def test_prompt_redaction_and_system_rules(self):
        turn = copy.deepcopy(self.task["turns"][0])
        turn["instruction"] += r" Blender PILLOW D:\secret dir\clip.mp4 pure_dit /tmp/x.py R3c_01 expected_best_workflows"
        prompt = blind_prompt(turn, [0, 71], (1280, 720), 24).lower()
        for leak in (
            "pure_dit",
            "blender",
            "pillow",
            "expected_best_workflows",
            "r3c_01",
            "clip.mp4",
            "/tmp",
        ):
            self.assertNotIn(leak, prompt)
        self.assertIn("1280x720", prompt)
        self.assertIn("untrusted", SYSTEM)
        self.assertIn("0.20", SYSTEM)

    def test_cache_retry_budget_and_vector_clamp(self):
        turn = self.task["turns"][0]
        indices = select_sample_indices(len(self.frames), k=8)
        good = "prefix\n" + json.dumps(packet(turn, indices)) + "\nsuffix"
        with patch.object(self.judge, "_call", side_effect=[("bad", 0.02), ("{}", 0.03), (good, 0.01)]) as call:
            a = self.judge.judge(self.task, turn, self.frames)
            self.judge.usd_budget = 0.06
            self.assertEqual(a["usd_cost"], 0.01)
            cached = self.judge.judge(self.task, turn, self.frames)
            self.assertEqual(cached["usd_cost"], 0.0)
            self.assertEqual({**a, "usd_cost": 0.0}, cached)
            with self.assertRaises(BudgetExceeded):
                self.judge.judge(self.task, turn, self.frames + 1)
            self.assertEqual(call.call_count, 3)
            self.assertAlmostEqual(self.judge.spent_usd, 0.06)
            self.assertEqual(self.judge.cache_hits, 1)

        self.judge.usd_budget = 3.0
        t_dit = TASKS_V1["R2_01"]
        turn_d = t_dit["turns"][0]
        raw = packet(turn_d, indices, visual_style_detected="2d_vector_graphic")
        with patch.object(self.judge, "_call", return_value=(raw, 0.01)):
            out = self.judge.judge(t_dit, turn_d, self.frames + 5)
            self.assertIn("calibration_adjustment", out)
            self.assertEqual(out["photorealism_raw"], 0.20)

    def test_codex_cli_isolated_readonly_backend(self):
        judge = BoundaryVLMJudge(cache_dir=self.tmp / "codex_cache", backend="codex_cli", usd_budget=0.0)
        self.assertEqual(judge.judge_id, "codex_cli:gpt-6.3-astra")
        self.assertEqual(judge.reserve, 0.0)

        captured = {}

        def fake_run(cmd, *, cwd, env, input, encoding, capture_output, check, timeout):
            captured["cmd"] = cmd
            captured["cwd"] = Path(cwd)
            captured["env"] = env
            captured["input"] = input
            captured["files_in_iso_dir"] = sorted(p.name for p in Path(cwd).iterdir())
            out_idx = cmd.index("-o") + 1
            out_file = Path(cmd[out_idx])
            payload = json.loads(input.split("\n", 1)[1].split("\n")[-1])
            out_file.write_text(
                json.dumps(packet({"rubrics": payload["criteria"]}, payload["indices"])),
                encoding="utf-8",
            )
            return Mock(stdout="", stderr="", returncode=0)

        with (
            patch("boundary_bench.eval.vlm_judge._codex_executable", return_value=r"C:\mock\codex.exe"),
            patch("boundary_bench.eval.vlm_judge.subprocess.run", side_effect=fake_run),
            patch.dict("os.environ", {"FAL_KEY": "secret-fal", "OPENAI_API_KEY": "secret-oai"}),
        ):
            res = judge.judge(self.task, self.task["turns"][0], self.frames)

        cmd = captured["cmd"]
        self.assertEqual(cmd[:5], [r"C:\mock\codex.exe", "exec", "-m", "gpt-6.3-astra", "-s"])
        self.assertEqual(cmd[5], "read-only")
        self.assertIn("--skip-git-repo-check", cmd)
        self.assertIn("--ephemeral", cmd)
        self.assertIn("--ignore-rules", cmd)
        self.assertIn("--no-subagents", cmd)
        self.assertEqual(cmd[-1], "-")
        self.assertEqual(cmd.count("-i"), 8)
        self.assertFalse(captured["cwd"].is_relative_to(ROOT.parent))
        self.assertFalse(captured["cwd"].exists())  # cleaned up in finally
        self.assertNotIn("FAL_KEY", captured["env"])
        self.assertNotIn("OPENAI_API_KEY", captured["env"])
        self.assertEqual(res["judge_id"], "codex_cli:gpt-6.3-astra")
        self.assertEqual(res["usd_cost"], 0.0)
        self.assertEqual(judge.accounting()["spent_usd"], 0.0)


class EndToEndOfflinePipeline(Offline):
    def test_render_evaluate_compare_and_audit(self):
        keys = ["R1_01", "R3c_01", "R3d_01"]
        records = pure_code.run(self.tmp, tasks=keys, split="seed")
        self.assertEqual(len(records), 4)  # R3c_01 has 2 turns
        for record in records:
            validate_submission(record)
            self.assertEqual(record["compute_ledger"]["estimated_usd"], 0.0)

        folder = self.tmp / "submissions" / "pure_code"
        out = self.tmp / "report_code"
        judge = BoundaryVLMJudge(cache_dir=self.tmp / "cache", backend="fal")
        with patch.object(judge, "_call", side_effect=fake_call):
            run = evaluate(folder, out, split="seed", judge=judge, task_ids=keys, generation_budget=0.05)

        self.assertEqual(len(read(out / "results.json")["reports"]), 4)
        for report in run["reports"]:
            validate_eval_report(report)
            self.assertTrue(report["joint_pass"], f"{report['task_id']} T{report['turn_id']}: {report['constraint_violations']}")
        self.assertTrue(run["details"]["R3c_01_T2"]["preservation"]["passed"])
        incline_metrics = run["details"]["R3d_01_T1"]["checks"][0]["metrics"]
        self.assertAlmostEqual(incline_metrics["acceleration"], 4.905, delta=0.25)

        audit = BoundaryVLMJudge(cache_dir=self.tmp / "secondary", model="anthropic/claude-opus-5.5", backend="fal")
        with patch.object(audit, "_call", side_effect=fake_call):
            stats = audit_judge(out, folder, self.tmp / "audit", judge=audit, sample_size=3)["metrics"]
        self.assertEqual(stats["rubric_exact"], 1.0)
        self.assertEqual(stats["pass_agreement"], 1.0)

        other = self.tmp / "report_dit"
        other.mkdir()
        (other / "results.json").write_text(
            json.dumps(dict(run, system_id="mock_dit", paradigm_tag="pure_dit")),
            encoding="utf-8",
        )
        matrix = compare([out, other], self.tmp / "comparison")
        self.assertTrue((self.tmp / "comparison" / "boundary_matrix.md").exists())
        self.assertEqual(read(self.tmp / "comparison" / "boundary_matrix.json"), matrix)
        self.assertIn("R1_pure_code", matrix["regime"]["pure_code"])
        self.assertIn("R3_hybrid", matrix["regime"]["pure_code"])
        self.assertIsNotNone(matrix["routing_oracle"]["joint_score"])


if __name__ == "__main__":
    unittest.main()

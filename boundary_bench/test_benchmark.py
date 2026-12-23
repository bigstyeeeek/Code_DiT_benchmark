"""Offline contract, physics, preservation, VLM/Codex-CLI mock, and end-to-end tests."""
import base64
from contextlib import nullcontext
import copy
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
from PIL import Image

from .baselines import hybrid_ref, pure_code, pure_dit
from .eval import ROOT, physics_gt as gt, trackers, ocr_eval as ocr, pairwise_elo as pw, runner
from .eval.compare import agreement, audit_judge, compare
from .eval.ocr_eval import eval_ocr, eval_text_targets
from .eval.preservation import eval_cumulative_drift, eval_preservation
from .eval.runner import evaluate
from .eval.scoring import lexicographic_rank_key, score_turn
from .eval.vision_metrics import CLIPDINOEncoder, eval_vision_metrics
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
        client.config = None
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
            extra_args={"width": 640, "height": 384, "frames": 39, "fps": 24},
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
        result = eval_cumulative_drift(a, b2, c2, mask1, mask2, psnr_min=29., ucr_max=.05)
        self.assertTrue(result["cumulative_drift"])
        for key in ("worst_frame_ucr", "outside_mask_psnr", "ucr_max", "psnr_min"):
            self.assertEqual(result[key], result["previous"][key])
        self.assertEqual((result["psnr_min"], result["ucr_max"]), (29., .05))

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


class FakeVisionEncoder:
    """Red and green channel values are CLIP and DINO angles in degrees."""
    clip_model = "test-clip"
    dino_model = "test-dino"

    def __init__(self, scale=1.):
        self.scale = scale
        self.prompts = []

    def _vectors(self, values):
        theta = np.deg2rad(values.astype(float)*self.scale)
        return np.stack([np.cos(theta), np.sin(theta)], axis=-1).astype(np.float32)

    def encode_clip_images(self, frames):
        return self._vectors(frames[:, 0, 0, 0])

    def encode_clip_text(self, text):
        self.prompts.append(text)
        return np.array([1., 0.], np.float32)

    def encode_dino_frames(self, frames, return_patches=False):
        _, h, w, _ = frames.shape
        grid = self._vectors(frames[:, ::h//2, ::w//2, 1])
        cls = grid[:, 0, 0]
        return (cls, grid) if return_patches else cls


class BlindVisionMetrics(Offline):
    def setUp(self):
        super().setUp()
        self.encoder = FakeVisionEncoder()

    def measure(self, frames, fps=24, text="draw", **options):
        return eval_vision_metrics(frames, fps, text, self.encoder, cache_dir=self.tmp, **options)

    def test_encoder_chunks_batches_and_register_tokens(self):
        # Run the production adapter without installing or fetching model weights.
        enc = CLIPDINOEncoder.__new__(CLIPDINOEncoder)
        enc.device, enc.batch_size = "cpu", 2
        enc._torch = Mock(inference_mode=nullcontext)
        enc._clip, enc._dino = Mock(), Mock()
        enc._clip.config.text_config.max_position_embeddings = 77
        enc._tokenizer = Mock(return_value={"input_ids": Mock(), "attention_mask": Mock()})
        enc._normalized = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
        words = [str(i) for i in range(100)]
        enc._clip.get_text_features.return_value = np.array([[3., 0.], [0., 1.], [2., 0.]])
        vector = enc.encode_clip_text(" ".join(words))
        np.testing.assert_allclose(vector, [2/np.sqrt(5), 1/np.sqrt(5)])
        call = enc._tokenizer.call_args
        self.assertEqual(call.args[0], [" ".join(words[i:i+45]) for i in (0, 30, 60)])
        self.assertTrue(call.kwargs["truncation"])
        self.assertEqual(call.kwargs["max_length"], 77)
        enc._dino.config.image_size, enc._dino.config.num_register_tokens = 224, 2
        def pixels(images, **kwargs):
            return {"pixel_values": Mock(to=lambda device: images)}
        enc._dino_images = enc._clip_images = pixels
        enc._clip.get_image_features.side_effect = lambda pixel_values: np.ones((len(pixel_values), 2))
        hidden = np.array([[1, 0], [1, 0], [1, 0], [0, 2], [2, 0], [1, 0], [0, 1]])
        enc._dino.side_effect = lambda pixel_values: Mock(last_hidden_state=np.tile(hidden, (len(pixel_values), 1, 1)))
        frames = np.zeros((3, 8, 8, 3), np.uint8)
        self.assertEqual(enc.encode_clip_images(frames).shape, (3, 2))
        cls, grid = enc.encode_dino_frames(frames, return_patches=True)
        self.assertEqual(enc._dino.call_count, 2)
        self.assertEqual(cls.shape, (3, 2))
        self.assertEqual(grid.shape, (3, 2, 2, 2))
        np.testing.assert_array_equal(grid[0, 0, 0], [0, 1])

    def test_dense_vbench_math_and_text_scaling(self):
        frames = np.zeros((3, 8, 8, 3), np.uint8)
        frames[:, 0, 0, :2] = [[0, 0], [60, 90], [120, 90]]
        v = self.measure(frames)
        expected = dict(dino_adjacent_consistency=.5, dino_subject_consistency=.25,
                        clip_adjacent_consistency=.5, clip_frame_consistency=.375,
                        dino_min_adjacent=0., clip_min_adjacent=.5, dino_drift_end=0.,
                        temporal_vision_score=.70*.5+.30*.3125,
                        clip_text_cosine=1/3, clip_text_score=2.5/3)
        for name, value in expected.items():
            self.assertAlmostEqual(v[name], value, places=6)
        self.assertTrue(v["vision_abrupt_subject_drop"])
        single = self.measure(frames[-1:])
        self.assertEqual(single["temporal_vision_score"], 1.)
        self.assertLess(single["clip_text_cosine"], 0.)
        self.assertEqual(single["clip_text_score"], 0.)
        for k in ("dino_preservation_similarity", "dino_preservation_min", "clip_edit_shift",
                  "dino_initial_preservation_similarity", "dino_asset_fidelity"):
            self.assertIsNone(single[k])
        smooth = np.broadcast_to(np.arange(96, dtype=np.uint8)[:, None, None, None], (96, 8, 8, 3)).copy()
        for fps, count in [(48, 16), (16, 24), (8, 32)]:
            v = self.measure(smooth, fps)
            self.assertEqual(v["sample_indices"], select_sample_indices(96, count))
            self.assertFalse(v["vision_abrupt_subject_drop"])
            self.assertGreater(v["temporal_vision_score"], .9)
        smooth[48:60, :, :, 1] = 170
        self.assertFalse(self.measure(smooth)["vision_abrupt_subject_drop"])
        smooth[48:60] = 170
        self.assertTrue(self.measure(smooth)["vision_abrupt_subject_drop"])

    def test_protected_patches_shift_and_cumulative_drift(self):
        prev = np.zeros((2, 16, 16, 3), np.uint8)
        after = prev.copy()
        after[:, :8, :8] = 90
        after[1, 8:, 8:] = 90
        mask = np.zeros((16, 16), bool)
        mask[:8, :8] = True
        union = np.broadcast_to(mask, prev.shape[:-1]).copy()
        union[1, 8:, 8:] = True
        v = self.measure(after, prev_frames=prev, edit_mask=mask, turn1_frames=prev+90, union_mask=union)
        self.assertAlmostEqual(v["dino_preservation_similarity"], 5/6)
        self.assertAlmostEqual(v["dino_preservation_min"], 2/3)
        self.assertAlmostEqual(v["clip_edit_shift"], -1.)
        self.assertAlmostEqual(v["dino_initial_preservation_similarity"], 0.)
        self.assertEqual(self.measure(after, prev_frames=prev, edit_mask=union)["dino_preservation_min"], 1.)
        mask[4:8] = False  # Exactly 50% protected counts as protected.
        for m in (mask, np.ones_like(mask), None):
            self.assertAlmostEqual(self.measure(after, prev_frames=prev, edit_mask=m)["dino_preservation_min"], .5)
        self.assertIsNone(self.measure(after, prev_frames=prev[:1])["dino_preservation_similarity"])

    def test_asset_anchors_and_cache_identity(self):
        frames = np.zeros((48, 8, 8, 3), np.uint8)
        frames[1:-1] = 90
        frames[-1] = 180
        refs = [dict(asset_id=name, image_u8=frames[i], sha256=str(i))
                for name, i in (("START", -1), ("End", -1), ("generic", 1))]
        mask = np.zeros((8, 8), bool)
        args = dict(video_sha256="a", prev_sha256="b", turn1_sha256="c", prev_frames=frames,
                    turn1_frames=frames, edit_mask=mask, union_mask=mask, ref_images=refs)
        v = self.measure(frames, **args)
        self.assertEqual(v["asset_fidelity_by_id"], {"START": 0., "End": 1., "generic": 1.})
        self.assertAlmostEqual(v["dino_asset_fidelity"], 2/3)
        self.assertEqual(self.measure(frames, **args), v)
        self.assertEqual(len(self.encoder.prompts), 1)
        for key, value in (("video_sha256", "d"), ("prev_sha256", "d"), ("turn1_sha256", "d"),
                           ("text", "new"), ("fps", 6), ("edit_mask", ~mask), ("union_mask", ~mask),
                           ("ref_images", [dict(refs[0], sha256="d"), *refs[1:]])):
            self.measure(frames, **{**args, key: value})
        self.encoder.clip_model = "clip-v2"
        self.measure(frames, **args)
        self.encoder.dino_model = "dino-v2"
        self.measure(frames, **args)
        self.assertEqual(len(self.encoder.prompts), 11)
        self.assertEqual(len(list(self.tmp.glob("*.json"))), 11)


class UnifiedLawScoring(Offline):
    def test_vision_temporal_fusion_and_floor(self):
        task = TASKS_V1["R1_01"]
        turn = task["turns"][0]
        p = packet(turn, temporal_coherence_raw=.81)
        old = score_turn(task, turn, p, vision=None)
        for value in (None, -1., 1.01, float("nan")):
            self.assertEqual(score_turn(task, turn, p, vision=dict(temporal_vision_score=value)), old)
        v = dict(temporal_vision_score=.64, vision_abrupt_subject_drop=True, clip_text_score=.30,
                 dino_preservation_similarity=.1)
        r = score_turn(task, turn, p, temporal=dict(has_abrupt_jump=True), vision=v)
        self.assertAlmostEqual(r["temporal_coherence"], (.64*old["temporal_coherence"]) * .75 * .5)
        self.assertIn("vision_abrupt_subject_drop", r["rsi_feedback"]["actionable_diagnosis"])
        self.assertIsNone(r["dino_preservation_similarity"])
        self.assertEqual(r["constraint_violations"], [])
        # High raw CLIP/DINO cosine must not rescue a failing VLM temporal score,
        # and dense mid-clip drift must still pull a high VLM score below 0.70.
        low_vlm = score_turn(task, turn, packet(turn, temporal_coherence_raw=.495),
                             vision=dict(temporal_vision_score=.995))
        self.assertLess(low_vlm["temporal_coherence"], .50)
        self.assertFalse(low_vlm["joint_pass"])
        mid_drift = score_turn(task, turn, packet(turn, temporal_coherence_raw=.95),
                               vision=dict(temporal_vision_score=.65))
        self.assertLess(mid_drift["temporal_coherence"], .70)
        self.assertFalse(mid_drift["joint_pass"])
        for flag in ("is_frozen_static", "is_blank_or_corrupt"):
            r = score_turn(task, turn, packet(turn), temporal={flag: True}, vision=dict(temporal_vision_score=1.))
            self.assertEqual((r["temporal_coherence"], r["joint_score"]), (0., 0.))
            self.assertIn(flag, r["constraint_violations"])
        r = score_turn(task, turn, packet(turn), vision=dict(clip_text_score=.299))
        self.assertEqual(r["constraint_violations"], ["clip_semantic_mismatch"])
        self.assertIn("clip_semantic_mismatch", r["rsi_feedback"]["actionable_diagnosis"])
        self.assertAlmostEqual(r["joint_score"], .60)
        self.assertFalse(r["joint_pass"])

    def test_relighting_grace_preserves_raw_checks_and_other_gates(self):
        task = TASKS_V1["R3c_01"]
        turn = task["turns"][1]
        p = dict(passed=False, preservation_rate=.94, worst_frame_ucr=.06, ucr_max=.06,
                 outside_mask_psnr=24., noop_suspected=False)
        checks = [trackers.result("c4", False, "Protected PSNR below 28 dB")]
        v = dict(dino_preservation_similarity=.92)
        def score(measurements, vision=v, judgment=None):
            return score_turn(task, turn, judgment or packet(turn), checks, preservation=measurements, vision=vision)
        old = score(p, None)
        self.assertEqual(old["preservation_score"], .94)
        self.assertEqual(old["constraint_violations"], ["c4", "preservation"])
        r = score(p)
        self.assertTrue(r["joint_pass"])
        self.assertAlmostEqual(r["preservation_score"], (.94*.92)**.5)
        self.assertEqual(r["rsi_feedback"]["failed_track1_checks"], ["c4"])
        for changes in (dict(noop_suspected=True), dict(worst_frame_ucr=.061), dict(outside_mask_psnr=23.99)):
            self.assertIn("preservation", score(dict(p, **changes))["constraint_violations"])
        self.assertIn("preservation", score(p, dict(dino_preservation_similarity=.919))["constraint_violations"])
        weak = packet(turn)
        for rubric, rating in zip(turn["rubrics"], weak["ratings"]):
            if rubric["dimension"] == "preservation":
                rating["rating"] = 1
        self.assertIn("preservation", score(p, judgment=weak)["constraint_violations"])
        self.assertIn("cumulative_drift", score(dict(p, cumulative_drift=True))["constraint_violations"])
        checks.append(trackers.result("c3", False, "OCR failed"))
        self.assertEqual(score(p)["constraint_violations"], ["c3"])

    def test_semantic_drift_gates(self):
        task = TASKS_FULL["R3c_02"]
        turn = task["turns"][2]
        for recent, initial, problems in ((.8, .8, []), (.79, 1., ["dino_preservation_drift"]),
                                          (1., .79, ["cumulative_drift"])):
            r = score_turn(task, turn, packet(turn), preservation=dict(passed=True, preservation_rate=1.),
                           vision=dict(dino_preservation_similarity=recent,
                                       dino_initial_preservation_similarity=initial))
            self.assertEqual(r["constraint_violations"], problems)
            self.assertEqual(r["joint_pass"], not problems)
            if problems:
                self.assertIn(problems[0], r["rsi_feedback"]["actionable_diagnosis"])
                self.assertGreater(r["joint_score"], 0.)
                self.assertLessEqual(r["joint_score"], .60)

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
        self.assertEqual(inject["joint_score"], 0.)
        self.assertGreater(hard_t1["joint_score"], 0.)
        for bad in (hard_t1, inject, zero_rubric):
            self.assertLessEqual(bad["joint_score"], .60)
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

        def make_isolated_dir(*, prefix):
            # Windows sandbox users cannot write into Python 3.14's owner-only mkdtemp.
            directory = Path(tempfile.gettempdir()) / (prefix + uuid4().hex)
            directory.mkdir()
            return str(directory)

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
            patch("boundary_bench.eval.vlm_judge.tempfile.mkdtemp", side_effect=make_isolated_dir),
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
    def test_three_turn_runner_reuses_encoder_and_unions_authorized_masks(self):
        key = "R3c_02"
        items = {(key, n): ({"compute_ledger": {}}, n) for n in (1, 2, 3)}
        first = np.zeros((3, 16, 16, 3), np.uint8)
        second = first.copy()
        second[:, :8, :8] = 90
        third = second.copy()
        third[:, 8:, 8:] = 90
        mask2 = second[0, :, :, 0] > 0
        mask3 = third[..., 0] != second[..., 0]
        np.save(self.tmp / f"{key}_T2.npy", mask2)
        np.save(self.tmp / f"{key}_T3.npy", mask3)
        decoded = [(frames, dict(fps=24, sha256=str(i))) for i, frames in enumerate((first, second, third), 1)]
        encoder = FakeVisionEncoder()

        def measure(*args, **kwargs):
            self.assertIs(args[3], encoder)
            if kwargs["video_sha256"] == "3":
                self.assertEqual((kwargs["prev_sha256"], kwargs["turn1_sha256"]), ("2", "1"))
                np.testing.assert_array_equal(kwargs["union_mask"], mask2 | mask3)
            return eval_vision_metrics(*args, **kwargs, cache_dir=self.tmp / "vision")

        with (patch("boundary_bench.eval.runner.admit", return_value=(("test", "pure_code"), items)),
              patch("boundary_bench.eval.runner.decode_video", side_effect=decoded),
              patch("boundary_bench.eval.runner.CLIPDINOEncoder", return_value=encoder) as init,
              patch("boundary_bench.eval.runner.eval_vision_metrics", new=measure)):
            run = evaluate(self.tmp / "submissions", self.tmp / "out", split="v1_full", task_ids=[key],
                           mask_dir=self.tmp, clip_model="c", dino_model="d", vision_device="cpu")
        init.assert_called_once_with(clip_model="c", dino_model="d", device="cpu")
        final = run["details"][f"{key}_T3"]
        self.assertEqual(final["vision"]["dino_initial_preservation_similarity"], 1.)
        self.assertEqual(final["preservation"]["initial"]["mask_source"], "custodian")
        self.assertEqual(final["preservation"]["preservation_rate"], 1.)

    # Keep integration results independent of installed OCR weights and thread counts.
    # Exercise dense sampling and target matching with fixed local transcriptions.
    @patch.object(ocr, "_engine", new=lambda: lambda frame: [
        ([], "PRESSURE 0-12 BAR", .98), ([], "f(t) = 4/pi * sum sin(n*t)/n", .99),
        ([], "N=1: 1.27", .94), ([], "N=3: 0.42", .96), ([], "N=5: 0.25", .97)])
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
        encoder = FakeVisionEncoder(scale=.05)
        def measure(frames, fps, instruction, injected, **kwargs):
            self.assertIs(injected, encoder)
            self.assertEqual(set(kwargs), {"prev_frames", "turn1_frames", "edit_mask", "union_mask",
                                           "ref_images", "video_sha256", "prev_sha256", "turn1_sha256"})
            for ref in kwargs["ref_images"]:
                self.assertEqual(set(ref), {"asset_id", "image_u8", "sha256"})
            return eval_vision_metrics(frames, fps, instruction, injected, cache_dir=self.tmp / "vision", **kwargs)

        with (patch.object(judge, "_call", side_effect=fake_call),
              patch("boundary_bench.eval.runner.eval_vision_metrics", new=measure)):
            run = evaluate(folder, out, split="seed", judge=judge, task_ids=keys, generation_budget=0.05,
                           vision_encoder=encoder)
        self.assertCountEqual(encoder.prompts, [t["instruction"] for k in keys for t in TASKS_V1[k]["turns"]])
        edit = run["details"]["R3c_01_T2"]["vision"]
        self.assertIn("A_img_graduated_dial", edit["asset_fidelity_by_id"])
        self.assertIsNotNone(edit["dino_preservation_similarity"])
        with patch("boundary_bench.eval.runner.CLIPDINOEncoder") as init:
            off = evaluate(folder, self.tmp / "off", task_ids=["R1_01"], vision_mode="off")
            init.assert_not_called()
        self.assertIsNone(off["details"]["R1_01_T1"]["vision"])
        self.assertIsNone(off["reports"][0]["clip_text_score"])

        self.assertEqual(len(read(out / "results.json")["reports"]), 4)
        for report in run["reports"]:
            validate_eval_report(report)
            self.assertTrue(report["joint_pass"], f"{report['task_id']} T{report['turn_id']}: {report['constraint_violations']}")
        self.assertTrue(run["details"]["R3c_01_T2"]["preservation"]["passed"])
        incline_metrics = run["details"]["R3d_01_T1"]["checks"][0]["metrics"]
        self.assertAlmostEqual(incline_metrics["acceleration"], 4.905, delta=0.25)

        audit = BoundaryVLMJudge(cache_dir=self.tmp / "secondary", model="anthropic/claude-opus-5.5", backend="fal")
        with patch.object(audit, "_call", side_effect=fake_call):
            audited = audit_judge(out, folder, self.tmp / "audit", judge=audit, sample_size=4)
        stats = audited["metrics"]
        expected = copy.deepcopy(run["reports"])
        for report in expected:
            self.assertEqual(report["vlm_judge"]["judge_id"], judge.judge_id)
            report["vlm_judge"]["judge_id"] = audit.judge_id
        self.assertCountEqual(audited["secondary"], expected)
        self.assertEqual(stats["rubric_exact"], 1.0)
        self.assertEqual(stats["pass_agreement"], 1.0)

        other = self.tmp / "report_dit"
        other.mkdir()
        (other / "results.json").write_text(
            json.dumps(dict(run, system_id="mock_dit", paradigm_tag="pure_dit")),
            encoding="utf-8",
        )
        matrix = compare([out, other], self.tmp / "comparison")
        markdown = (self.tmp / "comparison" / "boundary_matrix.md").read_text("utf8")
        self.assertIn("Off-the-Shelf Vision Baselines (CLIP / DINO) vs. Fused Law 1–3", markdown)
        self.assertIn("CLIP-Text | CLIP-Frame | DINO-Subj | DINO-Pres | DINO-Asset", markdown)
        baseline = matrix["vision_baselines"]["pure_code"]["R3_hybrid"]
        group = run["summary"]["regime"]["R3_hybrid"]
        self.assertAlmostEqual(baseline["vision_mean"], np.mean([group[k] for k in
                               ("clip_text_score", "clip_frame_consistency", "dino_subject_consistency")]))
        self.assertEqual(baseline["joint_score"], group["joint_score"])
        self.assertEqual(read(self.tmp / "comparison" / "boundary_matrix.json"), matrix)
        self.assertIn("R1_pure_code", matrix["regime"]["pure_code"])
        self.assertIn("R3_hybrid", matrix["regime"]["pure_code"])
        self.assertIsNotNone(matrix["routing_oracle"]["joint_score"])



class EvaluationUpgrades(Offline):
    def test_scale_and_seam_direction(self):
        for anchor in ("HIGHER IS ALWAYS BETTER", "0/1/2", "0.85-1.0", "0.0-0.20", "0.30-0.55",
                       "0.70-1.0", "severe flicker", "smooth natural motion", "MORE SEAMLESS",
                       "NEVER more visible seams", "0 = harsh sticker", "1 = partial blending",
                       "2 = completely seamless"):
            self.assertIn(anchor, SYSTEM)

    def test_r3c_01_h3_vs_h0(self):
        task = TASKS_V1["R3c_01"]
        t = task["turns"][0]
        checks = [trackers.result("c1", False, "PRESSURE typo")]
        h3 = score_turn(task, t, packet(t, photorealism_raw=.94), checks)
        h0 = score_turn(task, t, packet(t, photorealism_raw=.35, visual_style_detected="3d_cg_render"))
        self.assertAlmostEqual(h3["precision_score"], .65)
        w = derive_task_eval_profile(task, 1)["axis_weights"]
        self.assertAlmostEqual(h3["joint_score"], .60*.65*(1-.35*w["precision"]-.06*w["presentation"]))
        fatal = score_turn(task, t, packet(t), violations=["invalid_video"])
        near = score_turn(task, t, packet(t, graphic_clarity_raw=.8, temporal_coherence_raw=.8,
                                         ratings=[dict(x, rating=1) if x["id"]=="r1" else x
                                                  for x in packet(t)["ratings"]]))
        self.assertFalse(h3["joint_pass"])
        self.assertGreater(h3["joint_score"], h0["joint_score"])
        self.assertGreater(lexicographic_rank_key(near), lexicographic_rank_key(h3))
        self.assertGreater(lexicographic_rank_key(h3), lexicographic_rank_key(h0))
        self.assertGreater(lexicographic_rank_key(h0), lexicographic_rank_key(fatal))
        self.assertAlmostEqual(score_turn(task, t, packet(t), violations=["a","b","a"])["joint_score"], .36)

    def test_failed_positive_baseline_and_independent_review(self):
        key = "R3c_01"
        items = {(key, n): (dict(compute_ledger={}), n) for n in (1, 2)}
        row = dict(id="c1", authority="hard", status="unobservable", passed=None, evidence="empty")
        measured = [dict(temporal={}, checks=[row], preservation=None),
                    dict(temporal={}, checks=[], preservation=dict(passed=True, preservation_rate=1.))]
        judge = Mock()
        judge.judge.side_effect = [packet(t) for t in TASKS_V1[key]["turns"]]
        judge.accounting.return_value = dict(spent_usd=0.)
        with (patch.object(runner, "admit", return_value=(("test", "pure_code"), items)),
              patch.object(runner, "decode_video", return_value=([], dict(fps=24, sha256="x"))),
              patch.object(runner, "_measure", side_effect=measured)):
            run = evaluate(self.tmp, self.tmp, judge=judge, vision_mode="fast", task_ids=[key])
        self.assertGreater(run["reports"][0]["joint_score"], 0)
        self.assertIn("turn1_baseline_failed", run["reports"][1]["constraint_violations"])
        raw = run["details"][key+"_T1"]["raw_checks"]
        reviewed = runner.review_checks(TASKS_V1[key]["turns"][0], raw,
                                        dict(observed_transcriptions=["PRESSURE 0-12 BAR"]))
        self.assertEqual(raw[0]["status"], "unobservable")
        self.assertEqual((reviewed[0]["passed"], reviewed[0]["authority"]), (True, "hard"))

    def test_dense_ocr_and_cross_verification(self):
        for n, size in [(0,0), (5,5), (120,16), (192,24), (300,24)]:
            self.assertEqual(len(ocr.select_ocr_indices(n)), size)
        self.assertEqual(ocr._substring_cer("93.5", "HUD TEMP: 93.5 C"), 0)
        self.assertEqual(ocr._substring_cer("PRESSURE", "HUD PRESSXRE BAR"), 1/8)
        spec = dict(strings=["PRESSURE", "12"])
        v = dict(observed_transcriptions=[None, "", "PRESSURE 0-12 BAR"])
        for conf, text, ok in [(.84,"PRESSXRE",True), (.85,"PRESSXRE",False), (.99,"FOO",True)]:
            engine = Mock(return_value=[([],text,.2), ([],text,conf)])
            with patch.object(ocr, "_engine", return_value=engine):
                row = eval_text_targets(range(120), spec, fps=15)
                self.assertEqual(len(row["sample_indices"]), 24)
                start = eval_text_targets(range(120), dict(spec, at_start=True))
                self.assertEqual(start["sample_indices"], [0])
            self.assertEqual(row["targets"]["PRESSURE"]["confidence"], conf)
            orig = copy.deepcopy(row)
            final = ocr.cross_verify_ocr_with_vlm(row, spec, vlm=v)
            self.assertEqual(row, orig)
            self.assertEqual(final["passed"], ok)
            self.assertEqual(final["local_cer"], row["cer"])
            self.assertIn("12", final["cross_verified_targets"])
            garbled = dict(observed_transcriptions=["P?@!"])
            self.assertFalse(ocr.cross_verify_ocr_with_vlm(row, spec, vlm=garbled)["passed"])

    def test_motion_at_two_time_scales(self):
        frames = np.full((72,96,96,3), 100, np.uint8)
        frames[:, :10] = 0
        self.assertTrue(trackers.eval_temporal_signals(frames)["is_frozen_static"])
        self.assertFalse(trackers.eval_temporal_signals(frames, motion_required=False)["is_frozen_static"])
        needle, steam = frames.copy(), frames.copy()
        y, x = np.mgrid[:96,:96]
        for i in range(len(frames)):
            r = np.arange(32)
            theta = i * .002
            needle[i, 48-(r*np.cos(theta)).round().astype(int), 48+(r*np.sin(theta)).round().astype(int)] = 220
            steam[i,:,:,0] += (36*np.exp(-((x-30-i*.3)**2/20 + (y-38)**2/80))).astype(np.uint8)
        for clip in (needle, steam):
            signals = trackers.eval_temporal_signals(clip)
            self.assertFalse(signals["is_frozen_static"])
            self.assertGreater(signals["strided_dynamic_pixel_fraction"], 0.)
        self.assertEqual(signals["frozen_frame_ratio"], 1.)
        self.assertLess(signals["strided_frozen_ratio"], .88)

    def test_modes_and_alias(self):
        from .cli import main
        for flag in ("--vision-mode", "--video-metrics"):
            for mode in ("live", "auto", "off", "fast"):
                with patch.object(runner, "evaluate") as run:
                    main(["evaluate", "--submissions", "s", flag, mode])
                    self.assertEqual(run.call_args.kwargs["vision_mode"], mode)
        with (patch.object(runner, "admit", return_value=(("test","pure_code"), {})),
              patch.object(runner, "CLIPDINOEncoder", side_effect=OSError) as init):
            for mode in ("off", "fast", "auto"):
                evaluate(self.tmp, self.tmp, task_ids=["R1_01"], vision_mode=mode)
                self.assertIn("Vision metrics disabled", (self.tmp/"summary.md").read_text("utf8"))
            init.assert_called_once()
            with self.assertRaises(OSError):
                evaluate(self.tmp, self.tmp, task_ids=["R1_01"])
            init.side_effect = ValueError
            with self.assertRaises(ValueError):
                evaluate(self.tmp, self.tmp, task_ids=["R1_01"], vision_mode="auto")

    def test_position_bias_and_task_bootstrap(self):
        ab = dict.fromkeys(pw.DIMENSIONS, "A")
        ba = dict(zip(pw.DIMENSIONS, ["B", "tie", "A"]))
        scores, consistent = pw.debias(ab, ba)
        self.assertEqual(list(scores.values()), [1., .75, .5])
        self.assertEqual(list(consistent.values()), [True, False, False])
        matches = [dict(task_id=k, systems=["X","Y"], scores=s, consistent=consistent)
                   for k, s in [("t1", scores), ("t1", scores), ("t2", dict.fromkeys(pw.DIMENSIONS, .5))]]
        result = pw.summarize(matches)
        self.assertEqual(result, pw.summarize(matches[::-1]))
        self.assertEqual(result["overall"]["position_consistency_rate"], 0)
        self.assertEqual(result["overall"]["ratings"]["X"]["elo"], 1000)
        wins = result["controllability"]["ratings"]
        self.assertGreater(wins["X"]["elo"], wins["Y"]["elo"])
        self.assertEqual(wins["X"]["ci95"][0], 1000)
        self.assertGreater(wins["X"]["ci95"][1], wins["X"]["elo"])

    def test_blind_swap_cache_and_budget(self):
        key = "R3c_01"
        task = copy.deepcopy(TASKS_V1[key])
        task["turns"][0].update(instruction="SecretAlpha H3 Blender /private/test.mp4 system_id=evil",
                                hypothesis="private hypothesis")
        dirs = [Path("SecretAlpha"), Path("SecretBeta")]
        def admit(folder):
            return (folder.name, "pure_dit"), {(key,1): ({}, folder)}
        def decode(path, size, count, fps):
            return np.full((count, 4, 4, 3), dirs.index(path), np.uint8), {}
        judge = pw.PairwiseJudge(backend="fal", cache_dir=self.tmp/"cache", usd_budget=.5)
        with (patch.object(pw, "admit", side_effect=admit), patch.object(pw, "decode_video", side_effect=decode),
              patch.object(pw, "load_tasks", return_value={key:task}),
              patch.object(judge, "_call", return_value=(dict.fromkeys(pw.DIMENSIONS,"A"), .25)) as call):
            run = pw.run_pairwise(dirs, self.tmp, judge=judge)
            for i, (args, _) in enumerate(call.call_args_list):
                prompt, images = args
                for banned in ["Secret", "pure_dit", "H3", "Blender", "private", "evil", "system_id", key]:
                    self.assertNotIn(banned, prompt)
                self.assertEqual(len(images), 16)
                self.assertEqual([png(u)[-1,0,0] for u in images[:2]], [i,1-i])
            self.assertEqual(run["matches"][0]["scores"]["overall"], .5)
            self.assertEqual(read(self.tmp/"pairwise_elo.json"), run)
            self.assertTrue((self.tmp/"pairwise_elo.md").exists())
            pw.run_pairwise(dirs[::-1], self.tmp, judge=judge)
            self.assertEqual((judge.cache_hits, call.call_count), (2,2))
            with self.assertRaises(BudgetExceeded):
                judge.vote("different", [])
            with self.assertRaises(ValueError):
                pw.run_pairwise(dirs[:1]*2, self.tmp, judge=judge)

    def test_native_three_system_intersection(self):
        key = "R3c_01"
        dirs = [self.tmp/name for name in ("alpha", "beta", "gamma")]
        for i, folder in enumerate(dirs):
            folder.mkdir()
            (folder/"clip.mp4").write_bytes(bytes([i]))
        def admit(folder):
            items = {(key, n): ({}, folder/"clip.mp4") for n in range(1, 3 if folder != dirs[0] else 2)}
            return (folder.name, "opaque"), items
        judge = pw.PairwiseJudge(backend="gemini", cache_dir=self.tmp/"votes")
        votes = dict.fromkeys(pw.DIMENSIONS, "tie")
        with (patch.object(pw, "admit", side_effect=admit),
              patch.object(pw, "decode_video", return_value=(None, {})) as decode,
              patch.object(judge, "_call", return_value=(votes, .01)) as provider):
            run = pw.run_pairwise(dirs, self.tmp, task_ids=[key], send_video=True, judge=judge)
            self.assertEqual((decode.call_count, provider.call_count), (3, 6))
            self.assertEqual([m["turn_id"] for m in run["matches"]], [1, 1, 1])
            payloads = [call.args[1] for call in provider.call_args_list]
            for ab, ba in zip(payloads[::2], payloads[1::2]):
                self.assertEqual(ab, ba[::-1])
            for stats in run["dimensions"].values():
                self.assertEqual(stats["position_consistency_rate"], 1.)
                self.assertEqual(stats["ratings"]["gamma"]["ci95"], [1000., 1000.])
            with self.assertRaisesRegex(ValueError, "No common"):
                pw.run_pairwise(dirs, self.tmp, task_ids=["R1_01"], judge=judge)

    def test_unobservable_without_matching_transcription(self):
        spec = dict(strings=["BAR"])
        with patch.object(ocr, "_engine", return_value=lambda frame: []):
            row = eval_text_targets(range(20), spec)
        self.assertEqual(row["status"], "unobservable")
        result = ocr.cross_verify_ocr_with_vlm(row, spec, vlm=dict(observed_transcriptions=["XYZ"]))
        self.assertIs(result["passed"], False)
        self.assertEqual(result["vlm_cer"], {"BAR": 1.})
        self.assertIsNone(row["passed"])

    def test_native_payloads(self):
        for backend in ("codex_cli","fal","anthropic","openai"):
            with self.assertRaisesRegex(ValueError, "image-only"):
                pw.run_pairwise(["x","y"], judge_backend=backend, send_video=True)
        media = []
        with patch.object(pw, "decode_video", return_value=(None, {})) as decode:
            for value in (b"first", b"second"):
                path = self.tmp/"secret.mp4"
                path.write_bytes(value)
                media.append(pw._media(path, TASKS_V1["R3c_01"]["video"], None))
            self.assertEqual(decode.call_count, 2)
        reply = json.dumps(dict.fromkeys(pw.DIMENSIONS,"tie"))
        for backend in ("gemini","openai_compat"):
            judge = pw.PairwiseJudge(backend=backend, cache_dir=self.tmp)
            with (patch.dict("os.environ", GEMINI_API_KEY="fake", OPENAI_API_KEY="fake"),
                  patch("httpx.post") as post):
                post.return_value.json.return_value = dict(
                    choices=[dict(message=dict(content=reply))], candidates=[dict(content=dict(parts=[dict(text=reply)]))])
                judge.vote("Clip A then Clip B", media)
                body = post.call_args.kwargs["json"]
                if backend == "gemini":
                    parts = body["contents"][0]["parts"][1:]
                    self.assertEqual(parts, [dict(inlineData=dict(mimeType="video/mp4", data=u.split(",")[1]))
                                             for u in media])
                else:
                    self.assertEqual(body["messages"][1]["content"][1:],
                                     [dict(type="video_url", video_url=dict(url=u)) for u in media])
        fenced = "```json\n" + reply + "\n```"
        retry_judge = pw.PairwiseJudge(backend="fal", cache_dir=self.tmp / "retry_votes", usd_budget=1.0)
        with patch.object(retry_judge, "_call", side_effect=[("bad", 0.01), (fenced, 0.02)]) as call:
            self.assertEqual(retry_judge.vote("fenced check", []), dict.fromkeys(pw.DIMENSIONS, "tie"))
            self.assertEqual(call.call_count, 2)


if __name__ == "__main__":
    unittest.main()

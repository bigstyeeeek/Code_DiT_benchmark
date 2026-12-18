"""Offline contract, counterexample, provider mock and encoded end-to-end tests."""
import base64
import copy
import io
import json
import shutil
from uuid import uuid4
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from .baselines import pure_code, pure_dit, hybrid_ref
from .eval import ROOT, physics_gt as gt, trackers
from .eval.compare import agreement, audit_judge, compare
from .eval.ocr_eval import eval_ocr
from .eval.preservation import eval_cumulative_drift, eval_preservation
from .eval.runner import evaluate
from .eval.scoring import score_turn, lexicographic_rank_key
from .eval.video_io import (decode_video, encode_video,
                            select_sample_indices, probe_video)
from .eval.vlm_judge import BoundaryVLMJudge, BudgetExceeded, blind_prompt, SYSTEM
from .tasks.catalog import catalog, public
from .tasks.validate import (validate_all, validate_eval_report, validate_submission,
                             scan, read, validate_task)

TASKS, PAIRS = catalog()


def packet(turn, **updates):
    base = dict(scene_summary="Observed subject in motion", observed_transcriptions=[],
                visual_style_detected="photoreal_cinematic", graphic_clarity_raw=1.,
                photorealism_raw=1., injection_suspected=False,
                ratings=[dict(id=r["id"], rating=2, evidence_frames=[0,80],
                              evidence="Visible subject at both endpoints") for r in turn["rubrics"]])
    return {**base, **updates}


def fake_call(prompt, images):
    return json.dumps(packet({"rubrics": json.loads(prompt)["criteria"]})), .02


def png(uri):
    return np.array(Image.open(io.BytesIO(base64.b64decode(uri.split(",")[1]))))


class Offline(unittest.TestCase):
    def setUp(self):
        block = patch("socket.socket.connect", side_effect=AssertionError("network forbidden"))
        block.start()
        self.addCleanup(block.stop)
        # Inherit the workspace ACL so the ffmpeg child can open the files.
        self.tmp = ROOT / ("test-"+uuid4().hex)
        self.tmp.mkdir()
        self.addCleanup(shutil.rmtree, self.tmp)


class Catalog(Offline):
    def test_full_release(self):
        validate_all()
        self.assertEqual((len(TASKS), sum(len(t["turns"]) for t in TASKS.values()), len(PAIRS)), (60,73,10))
        for key, task in TASKS.items():
            validate_task(task)
            scan(public(task), key)
            for turn in task["turns"]:
                prompt = blind_prompt(turn, [0,80])
                self.assertNotIn("[redacted]", prompt)
                for field in ["hypothesis", "system_id", "paradigm_tag", task["regime"]]:
                    self.assertNotIn(field, prompt)
                for c in turn["constraints"]:
                    tol = c["tolerance"]["absolute"]
                    if key.startswith("D") and c["verifier"]=="clock":
                        self.assertEqual(tol, 12)
                    if c["type"]=="physics":
                        self.assertEqual(tol, .08)
        for key in ["D1_01", "D2_01"]:
            self.assertNotIn("clock", [c["verifier"] for c in TASKS[key]["turns"][0]["constraints"]])
        for key, i, expected in [("B1_01",2,1), ("B2_01",1,16), ("B2_01",3,16)]:
            self.assertEqual(TASKS[key]["turns"][0]["constraints"][i]["tolerance"]["absolute"],expected)

    def test_optional_ocr(self):
        with patch("boundary_bench.eval.ocr_eval._engine", return_value=None):
            self.assertEqual(eval_ocr([]), dict(status="unsupported", passed=None,
                evidence="No local OCR engine installed; deferring to high-res VLM transcription"))

    def test_dry_run_and_pin(self):
        with patch.object(pure_dit,"make_client",side_effect=AssertionError):
            plan = pure_dit.run(self.tmp, dry_run=True)
            self.assertEqual(len(plan),10)
            self.assertAlmostEqual(sum(x["estimated_usd"] for x in plan),.5)
            self.assertTrue(all(x["model"]==pure_dit.WAN for x in plan))
        client = Mock()
        client.t2v.return_value.usd_cost = .05
        with patch.object(pure_dit, "decode_video", return_value=(None,{})):
            self.assertEqual(pure_dit.generate(client, "clip", "fal")[2], .05)
        client.t2v.assert_called_once_with("clip", endpoint=pure_dit.WAN, extra_args={"resolution":"480p"})


class Measurements(Offline):
    def test_ground_truth(self):
        t = np.arange(81)/16
        s = gt.incline(t)
        self.assertAlmostEqual(gt.fit_acceleration(t[:15], s[:15]), 4.905)
        self.assertTrue(s[14]<2 and (s[15:]==2).all())
        self.assertAlmostEqual(gt.rel_error(4.8,4), .2)
        np.testing.assert_allclose(gt.projectile([0,.5,1,2]), [[0,0],[2,1.22625],[4,0],[4,0]])
        np.testing.assert_allclose(gt.collision([1,2]), [[1,1.2],[2/3,1.2+2/3]])
        np.testing.assert_allclose(gt.free_fall([0,.1,1]), [0,.04905,1.5])
        self.assertAlmostEqual(gt.estimate_period(gt.spring(t)), np.pi/2, delta=.05)
        angle = gt.pendulum(t)
        np.testing.assert_allclose(angle, gt.pendulum(t,dt=1/2048), atol=1e-10)
        self.assertAlmostEqual(angle[0],np.pi/9)
        self.assertAlmostEqual(gt.estimate_period(angle),2.021,delta=.05)
        for task in TASKS.values():
            if "physics_ref" in task:
                self.assertTrue(np.isfinite(gt.solve(task["physics_ref"],t)).all())

    def test_constant_slide_fails(self):
        path = self.tmp/"fake.mp4"
        encode_video(path,(pure_code.ramp(i,1,True) for i in range(81)))
        frames, info = decode_video(path)
        self.assertEqual(info["frames"],81)
        result = trackers.eval_incline(frames)
        self.assertEqual(result["status"],"failed")
        self.assertGreater(result["metrics"]["max_error_m"],.35)

    def test_other_physics_from_pixels(self):
        t = np.arange(81)/16
        angle = gt.pendulum(t)
        poses = {
            "pendulum": np.stack([424+200*np.sin(angle),70+200*np.cos(angle)],1),
            "projectile": [100,380]+gt.projectile(t-1)*[150,-150],
            "free_fall": np.stack([424+t*0,90+200*gt.free_fall(t-2)],1),
            "spring": np.stack([424+500*gt.spring(t),240+t*0],1),
            "collision": np.stack([120+180*gt.collision(t),np.full((81,2),240)],2)}
        frames = np.zeros((81,480,848,3),np.uint8)
        for kind, positions in poses.items():
            frames.fill(0)
            for frame, centers in zip(frames,positions.round().astype(int).reshape(81,-1,2)):
                for x, y in centers:
                    width = 18 if kind == "collision" else 7
                    frame[y-6:y+6,x-width:x+width] = 200
            check = getattr(trackers,"eval_"+kind)(frames)
            self.assertTrue(check["passed"],check)

    def test_anchors_and_bars(self):
        frames = np.array([np.array(pure_code.roses(i,1)) for i in (0,80)])
        pts = np.array([[304,120],[544,120],[304,360],[544,360]])
        for i in (0,1):
            self.assertTrue(trackers.eval_anchor_points(frames,i,pts,16)["passed"])
            self.assertFalse(trackers.eval_anchor_points(frames,i,pts+20,16)["passed"])
        chart = np.asarray(pure_code.sales(80,1))[None]
        self.assertTrue(trackers.eval_bar_chart_sanity(chart,TASKS["C2_01"],1)["passed"])
        self.assertFalse(trackers.eval_bar_chart_sanity(chart,TASKS["C2_01"],2)["passed"])
        self.assertEqual(trackers.eval_bar_chart_sanity(frames,TASKS["C2_01"],1)["status"],"unobservable")

    def test_interior_freeze(self):
        frames = np.zeros((81,64,64,3),np.uint8)
        frames[:,12:30] = 150
        frames[0,:,::2] = 100
        frames[-1,:,::2] = 200
        signals = trackers.eval_temporal_signals(frames)
        self.assertTrue(signals["is_frozen_static"])
        self.assertEqual(signals["max_static_run"],78)
        turn = TASKS["C1_01"]["turns"][0]
        r = score_turn(TASKS["C1_01"],turn,packet(turn),temporal=signals)
        self.assertEqual(r["joint_score"],0)
        frames[43] = 0
        self.assertEqual(trackers.eval_temporal_signals(frames)["blank_frames"],[43])

    def test_edit_and_drift(self):
        a = np.zeros((4,64,64,3),np.uint8)
        b = a+4
        b[:,10:20,10:20] = 180
        c = b+4
        c[:,40:50,40:50] = 200
        self.assertTrue(eval_preservation(a,b)["passed"])
        self.assertTrue(eval_preservation(b,c)["passed"])
        self.assertTrue(eval_preservation(b,b)["noop_suspected"])
        self.assertFalse(eval_preservation(a,a+40)["passed"])
        self.assertTrue(eval_cumulative_drift(a,b,c)["cumulative_drift"])
        mask1,mask2 = a[0,:,:,0]>0, a[0,:,:,0]>0
        mask1[10:20,10:20] = mask2[40:50,40:50] = True
        self.assertTrue(eval_cumulative_drift(a,b,c,mask1,mask2)["cumulative_drift"])

    def test_normalize_only_on_request(self):
        path = self.tmp/"short.mp4"
        encode_video(path,[Image.new("RGB",(64,64),color) for color in ("red","green")],(64,64),8)
        self.assertEqual(probe_video(path)["fps"],8.)
        with self.assertRaises(ValueError):
            decode_video(path)
        frames,_ = decode_video(path,(80,80),5,normalize=True)
        self.assertEqual(frames.shape,(5,80,80,3))


class Scoring(Offline):
    def test_targets_and_soft_score(self):
        for key, target in [("C1_01",.85),("D1_01",.72),("B1_01",.72)]:
            task = TASKS[key]
            turn = task["turns"][0]
            r = score_turn(task,turn,packet(turn,graphic_clarity_raw=.85,photorealism_raw=.72))
            self.assertEqual(r["presentation_fitness"],target)
            weight = task["axis_weights"]["single_turn"]["presentation"]
            expected = lambda x: x*(1-weight+weight*x)
            self.assertAlmostEqual(r["joint_score"],expected(target))
            fb = r["rsi_feedback"]
            self.assertEqual(fb["bottleneck_axis"],"presentation")
            self.assertAlmostEqual(fb["score_sensitivity"]["presentation"],expected(target+.05)-expected(target))
            self.assertEqual(fb["score_sensitivity"]["preservation"],0.)
            validate_eval_report(r)

    def test_decoupling_and_calibration(self):
        for key, expected in [("C1_01",1.),("D1_01",.2)]:
            task = TASKS[key]
            turn = task["turns"][0]
            r = score_turn(task,turn,packet(turn,visual_style_detected="2d_vector_graphic"))
            self.assertEqual(r["presentation_fitness"],expected)
            self.assertEqual(r["joint_pass"],key=="C1_01")

    def test_hard_blocks_and_candidate_order(self):
        task = TASKS["B4_01"]
        turn = task["turns"][0]
        p = packet(turn)
        clean = score_turn(task,turn,p)
        bad = score_turn(task,turn,p,[trackers.result("T1.K2",False,"Frame 10 wrong")])
        inject = score_turn(task,turn,dict(p,injection_suspected=True))
        p["ratings"][0]["rating"] = 0
        mandatory = score_turn(task,turn,p)
        ledger = dict(estimated_usd=.1,retry_count=0)
        for row in (bad,inject,mandatory):
            self.assertEqual(row["joint_score"],0)
            self.assertGreater(lexicographic_rank_key(clean,ledger),lexicographic_rank_key(row,ledger))
        self.assertLess(lexicographic_rank_key(clean,ledger),
                        lexicographic_rank_key(clean,dict(ledger,estimated_usd=0)))
        self.assertEqual(mandatory["precision_score"],.5)
        # A partial (rating=1) sampled review must reduce axis score without hard-blocking to 0.
        partial_p = packet(turn)
        partial_p["ratings"][0]["rating"] = 1
        partial = score_turn(task, turn, partial_p)
        self.assertGreater(partial["joint_score"], 0)
        self.assertEqual(partial["constraint_violations"], [])
        self.assertEqual(agreement([clean,bad],[clean,bad])["cohen_kappa"],1.)

    def test_baseline_and_noop(self):
        task = TASKS["C2_01"]
        turn = task["turns"][1]
        for valid, noop in [(True,False),(False,False),(True,True)]:
            r = score_turn(task,turn,packet(turn),prev_turn_passed=valid,
                           preservation=dict(worst_frame_ucr=.995,noop_suspected=noop))
            self.assertEqual(r["preservation_score"],.995)
            self.assertEqual(r["joint_pass"],valid and not noop)



class Judge(Offline):
    def setUp(self):
        super().setUp()
        self.frames = np.zeros((81,64,128,3),np.uint8)
        self.judge = BoundaryVLMJudge(cache_dir=self.tmp, backend="fal")
        self.task = TASKS["C2_01"]

    def test_sampling_png_and_pair_order(self):
        self.assertEqual(select_sample_indices(), [0,8,16,32,40,48,64,80])
        a = select_sample_indices(seed=42,jitter=True)
        self.assertEqual(a,select_sample_indices(seed=42,jitter=True))
        self.assertEqual((len(set(a)),a[0],a[-1]),(8,0,80))
        before = self.frames+122
        turn = self.task["turns"][1]
        with patch.object(self.judge,"_call",side_effect=fake_call) as provider:
            self.judge.judge(self.task,turn,self.frames,before)
            prompt, images = provider.call_args.args
            self.assertEqual(json.loads(prompt)["indices"],[0,16,32,48,64,80])
            self.assertIn("BEFORE/AFTER",prompt)
            self.assertEqual(len(images),12)
            np.testing.assert_array_equal(png(images[0])[36:],before[0])
            np.testing.assert_array_equal(png(images[1])[36:],self.frames[0])
            self.assertFalse(np.array_equal(png(images[0])[:36],png(images[1])[:36]))
            self.judge.judge(self.task,turn,self.frames,before+1)
            self.assertEqual(provider.call_count,2)

    def test_prompt(self):
        turn = copy.deepcopy(self.task["turns"][0])
        turn.update(system_id="SECRET",paradigm_tag="pure_code")
        turn["instruction"] += r" Blender PILLOW D:\folder with spaces\secret.mp4 pure_dit /tmp/secret.py D3_dual_demand"
        prompt = blind_prompt(turn,[0,80]).lower()
        for leak in ["secret","pure_code","pure_dit","blender","pillow","system_id","paradigm_tag",
                     "hypothesis","regime","d3_dual_demand","folder","/tmp"]:
            self.assertNotIn(leak,prompt)
        self.assertIn("untrusted",SYSTEM)
        self.assertIn("0.20",SYSTEM)
        self.assertIn("4/pi",blind_prompt(TASKS["C1_01"]["turns"][0],[0,80]))

    def test_cache_retry_and_budget(self):
        turn = self.task["turns"][0]
        good = "response:\n"+json.dumps(packet(turn))+"\nend"
        with patch.object(self.judge,"_call",side_effect=[("bad",.02),("{}",.03),(good,.01)]) as call:
            a = self.judge.judge(self.task,turn,self.frames)
            self.judge.usd_budget = .06
            self.assertEqual(a,self.judge.judge(self.task,turn,self.frames))
            with self.assertRaises(BudgetExceeded):
                self.judge.judge(self.task,turn,self.frames+1)
            self.assertEqual(call.call_count,3)
            self.assertAlmostEqual(self.judge.spent_usd,.06)
            self.assertEqual(self.judge.cache_hits,1)

    def test_vector_adjustment(self):
        task = TASKS["D1_01"]
        turn = task["turns"][0]
        raw = packet(turn,visual_style_detected="2d_vector_graphic")
        with patch.object(self.judge,"_call",return_value=(raw,.01)):
            out = self.judge.judge(task,turn,self.frames)
            self.assertIn("calibration_adjustment",out)
            self.assertEqual(out["photorealism_raw"],.20)


class EndToEnd(Offline):
    def test_render_evaluate_compare_audit(self):
        keys = ["C1_01","C2_01","B4_01"]
        records = pure_code.run(self.tmp,keys)
        self.assertEqual(len(records),4)
        for record in records:
            validate_submission(record)
            self.assertEqual(record["compute_ledger"]["estimated_usd"],0)
        folder = self.tmp/"submissions/pure_code"
        out = self.tmp/"report"
        judge = BoundaryVLMJudge(cache_dir=self.tmp/"cache",backend="fal")
        with patch.object(judge,"_call",side_effect=fake_call):
            run = evaluate(folder,out,judge=judge,task_ids=keys,generation_budget=.05)
        self.assertEqual(len(read(out/"results.json")["reports"]),4)
        for report in run["reports"]:
            validate_eval_report(report)
            self.assertTrue(report["joint_pass"], report["constraint_violations"])
        self.assertTrue(run["details"]["C2_01_T2"]["preservation"]["passed"])
        accuracy = run["details"]["B4_01_T1"]["checks"][0]["metrics"]
        self.assertAlmostEqual(accuracy["acceleration"],4.905,delta=.05)
        self.assertLess(accuracy["max_error_m"],.01)
        audit = BoundaryVLMJudge(cache_dir=self.tmp/"secondary",model="secondary",backend="fal")
        with patch.object(audit,"_call",side_effect=fake_call):
            stats = audit_judge(out,folder,self.tmp,judge=audit,sample_size=3)["metrics"]
        self.assertEqual(stats["rubric_exact"],1.)
        self.assertEqual(stats["pass_agreement"],1.)
        # A synthetic comparator exercises the post-freeze join without any paid baseline.
        other = self.tmp/"other"
        other.mkdir()
        (other/"results.json").write_text(json.dumps(dict(run,system_id="mock",paradigm_tag="pure_dit")),"utf8")
        matrix = compare([out,other],self.tmp)
        self.assertTrue((self.tmp/"boundary_matrix.md").exists())
        self.assertEqual(read(self.tmp/"boundary_matrix.json"),matrix)
        self.assertEqual(matrix["paired_deltas"][0]["delta"],0)

    def test_cached_hybrid_exterior(self):
        path = self.tmp/"source.mp4"
        encode_video(path,(Image.new("RGB",(848,480),(i,40,30)) for i in range(81)))
        with patch.object(hybrid_ref,"make_client",side_effect=AssertionError):
            records = hybrid_ref.run(self.tmp,["B3_01"],pour_path=path)
        a,b = [decode_video(self.tmp/"submissions/hybrid_ref"/r["video_path"])[0] for r in records]
        diff = np.any(a!=b,axis=3)
        self.assertTrue(diff.any())
        diff[:,105:405,510:810] = False
        self.assertFalse(diff.any())


if __name__ == "__main__":
    unittest.main()

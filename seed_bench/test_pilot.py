import hashlib
import json
import shutil
import uuid
import unittest

from contextlib import chdir
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from dit_api import DiTConfig, FalDiTClient, BudgetExceededError
from . import pilot
from .render import OUT, decode, task, frame, N, simulate, domino, PIVOTS, L, W, R, CONTACT
from .metrics import edit, measure, richness, rim_stats


class PilotTests(unittest.TestCase):
    def setUp(self):
        folder = Path.cwd() / "cache" / uuid.uuid4().hex
        folder.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, folder)
        self.enterContext(chdir(folder))
        self.cfg = DiTConfig(fal_key="test-only", fal_billing_key="billing-only")
        self.client = FalDiTClient(self.cfg)

    def test_billing(self):
        self.assertNotIn("test-only", repr(self.cfg))
        with patch("requests.get") as get:
            ok = Mock(status_code=200)
            ok.json.return_value = {"prices":[dict(endpoint_id=self.cfg.model_t2i,
                                                   unit_price=.004, currency="USD", unit="megapixel")]}
            get.side_effect = [Mock(status_code=401),ok,ok]
            self.client.probe([self.cfg.model_t2i])
            self.assertEqual(self.client.quote(self.cfg.model_t2i,{"image_size":dict(width=512,height=512)}),.004)
            self.assertEqual(self.client.status,{"pricing":[401,200],"usage":[200]})
            get.side_effect = None
            get.return_value = ok
            ok.json.return_value = {"billing_events":[dict(request_id="a",cost_total=.08),
                                                       dict(request_id="b",cost_estimate_nano_usd=30000000),
                                                       dict(request_id="other",cost_total=14)]}
            self.assertEqual(self.client.charges({"a","b"}),{
                "a":dict(settled_usd=.08,price_source="cost_total"),
                "b":dict(estimated_usd=.03,price_source="cost_estimate_nano_usd")})

    def test_budget(self):
        self.cfg.usd_budget = .01
        with self.assertRaises(BudgetExceededError):
            self.client.t2v("test")

    def test_matrix(self):
        self.assertEqual(len(set(pilot.MATRIX)),24)
        from .render import inputs, code
        inputs()
        from .render import encode
        code(5,0,OUT/"base.mp4")
        a=decode(OUT/"base.mp4")
        s=task(5,1)
        wrong=s | {"card":task(5,0)["card"]}
        encode(OUT/"wrong.mp4",(frame(5,j/80,wrong) for j in range(N)))
        bad=decode(OUT/"wrong.mp4")
        self.assertFalse(edit(5,a,bad,s,measure(5,bad,s,pilot.reference(5)))["edit_applied"])
        with patch("dit_api.fal_client_wrapper.fal_client.SyncClient") as sdk, \
             patch("requests.post") as post, patch("requests.get") as get:
            sdk.return_value.upload_file.return_value="https://fixture/asset"
            sdk.return_value.get_handle.return_value.get.return_value={
                "images":[{"url":"image"}],"video":{"url":"video"}}
            def submit(*args,**kw):
                result=Mock(status_code=200)
                result.json.return_value={"request_id":str(post.call_count)}
                return result
            post.side_effect=submit
            def download(url,**kw):
                data=OUT/("first.png" if url=="image" else "depth.mp4")
                return Mock(content=data.read_bytes())
            get.side_effect=download
            for repeat in range(2):
                for i,w,v in pilot.MATRIX:
                    if w==1:
                        continue
                    s=task(i,v)
                    result=pilot.generate(self.client,i,w,s)
                    self.assertEqual(result.cache_hit,bool(repeat or (w in (3,5) and v)))
                    self.assertGreater(result.native_pixels_frames,0)
                    if result.cache_hit:
                        self.assertEqual((result.usd_cost,result.dit_calls,result.dit_pixels_frames),(0,0,0))
                    else:
                        self.assertGreater(result.dit_pixels_frames,0)
                    if not repeat and (w!=2 or i==1):
                        path=OUT/f"mock_{w}_{v}.mp4"
                        pilot.compose(i,w,s,result.local_path,path)
                        delivered = decode(path)
                        self.assertEqual(len(delivered),81)
                        if w == 4:
                            native = decode(result.local_path)
                            for j in (0,-1):
                                self.assertLess(abs(delivered[j].astype(float)-native[j]).mean(),2)
            self.assertEqual(post.call_count,13)
            self.assertEqual(sdk.return_value.upload_file.call_count,5)
            self.assertAlmostEqual(self.client.spent,.908)
            payloads=[a.kwargs["json"] for a in post.call_args_list]
            self.assertTrue(any("end_image_url" in p for p in payloads))
            self.assertTrue(any(p.get("task")=="inpainting" and "mask_video_url" in p for p in payloads))
            self.assertTrue(any(p.get("task")=="depth" for p in payloads))
            for i in (3,5):
                a,b=[decode(OUT/f"mock_{i}_{v}.mp4") for v in (0,1)]
                s=task(i,1)
                m=measure(i,b,s,pilot.reference(i))
                result=edit(i,a,b,s,m)
                self.assertTrue(result["edit_applied"])
                self.assertGreater(result["outside_ssim"],.95)


    def test_area_and_estimate_provenance(self):
        rows = []
        for v in (0,1):
            call = dict(cache_key="plate",cache_hit=True,cache_savings_usd=.003,
                        native_pixels_frames=848*480,dit_pixels_frames=0)
            rows.append(dict(task=3,pipeline=3,status="ok",version=v,call=call))
        data = pilot.costs(rows,self.client)
        pair = data["costs"][0]
        self.assertEqual(pair["cold_create_usd"],.003)
        self.assertEqual(pair["marginal_edit_usd"],0)
        self.assertEqual(data["settled_usd"],0)
        for row in rows:
            self.assertAlmostEqual(row["native_dit_pixel_ratio"],1/81)
            self.assertTrue(.6 < row["visible_dit_area_ratio"] < .8)
        rows[0]["call"].update(cache_hit=False,request_id="a",settled_usd=None,estimated_usd=.003)
        with patch.object(self.client,"charges",return_value={
                "a":dict(price_source="cost_estimate_nano_usd",estimated_usd=.002)}):
            data = pilot.costs(rows,self.client)
        self.assertIsNone(data["settled_usd"])
        self.assertEqual(data["estimated_usd"],.002)


def fixture(i,v=0):
    spec = task(i,v)
    return np.stack([np.asarray(frame(i,j/80,spec)) for j in range(N)])


class AdversarialTests(unittest.TestCase):
    def test_chart_static_and_wrong_count(self):
        s = task(1,1)
        a,b = fixture(1),fixture(1,1)
        self.assertTrue(measure(1,b,s)["chart_valid"])
        frozen = np.broadcast_to(b[-1], b.shape)
        self.assertFalse(measure(1,frozen,s)["bar_growth_ok"])
        b[:,120:400,40:75] = (65,235,205)
        b[:,120:400,750:785] = (65,235,205)
        m = measure(1,b,s)
        self.assertEqual(m["bar_count"],6)
        self.assertFalse(m["chart_valid"])
        b[:,:,:448] = b[:,:,576:] = (12,24,39)
        m = measure(1,b,s)
        self.assertEqual(m["bar_count"],1)
        self.assertFalse(m["bar_count_ok"])
        result = edit(1,a,b,s,m)
        self.assertFalse(result["unaffected_bars_intact"])
        self.assertFalse(result["edit_applied"])

    def test_noise_and_frozen_noise(self):
        rng = np.random.default_rng(7)
        noise = rng.integers(0,256,(81,128,192,3),dtype=np.uint8)
        y,x = np.mgrid[:128,:192]
        surface = np.stack([120+80*np.sin(x*.1+y*.2),120+80*np.cos(x*.2),y],-1)
        clean = richness(np.stack([np.roll(surface,j*4,1) for j in range(N)]).astype(np.uint8))
        self.assertTrue(clean["coherent_video"])
        for bad in (noise,np.broadcast_to(noise[0],noise.shape)):
            m = richness(bad)
            self.assertTrue(m["noise_flag"])
            self.assertFalse(m["coherent_video"])
            self.assertLess(m["spatial_autocorr"],.05)
            self.assertLess(m["coherent_motion_ratio"],clean["coherent_motion_ratio"])

    def test_square_and_missing_curve(self):
        s = task(3,1)
        a,b = fixture(3),fixture(3,1)
        m = measure(3,b,s)
        self.assertTrue(m["curve_valid"])
        self.assertTrue(m["bg_is_static"])
        b[np.arange(81)%10!=0,316:450,310:795] = 0
        self.assertFalse(measure(3,b,s)["curve_growth_ok"])
        b[:,316:450,310:795] = 0
        b[:,370:400,420:450] = (255,174,82)
        m = measure(3,b,s)
        self.assertFalse(m["curve_geometry_ok"])
        self.assertFalse(edit(3,a,b,s,m)["edit_applied"])

    def test_black_interiors_and_cuts(self):
        a = fixture(4)
        ref = a[[0,-1]].copy()
        s = task(4,0)
        self.assertTrue(measure(4,a,s,ref)["transition_continuous"])
        a[:40],a[40:] = ref[0],ref[1]
        cut = measure(4,a,s,ref)
        self.assertGreater(cut["max_adjacent_jump_ratio"],10)
        self.assertFalse(cut["transition_continuous"])
        a[1:-1] = 0
        m = measure(4,a,s,ref)
        self.assertEqual(m["interior_non_blank_ratio"],0)
        self.assertEqual(m["min_foreground_area"],0)
        self.assertGreater(m["boundary_jump_ratio"],10)
        self.assertFalse(m["transition_continuous"])

    def test_empty_pour_flash_and_paste_seam(self):
        s = task(5,1)
        a,b = fixture(5),fixture(5,1)
        self.assertTrue(measure(5,b,s)["roi_dynamics_ok"])
        b[:-1] = a[:-1]
        result = edit(5,a,b,s,measure(5,b,s))
        self.assertAlmostEqual(result["temporal_persistence"],1/81)
        self.assertFalse(result["edit_applied"])
        x,y,r,h = s["roi"]
        b[:,y:h,x:r] = 0
        self.assertFalse(measure(5,b,s)["roi_dynamics_ok"])
        b[:,y:h,x:r] = 230
        seam = rim_stats(b,s["roi"])
        self.assertTrue(seam["hard_seam"])
        self.assertGreater(seam["rim_gradient_step_ratio"],2)
        self.assertGreater(seam["rim_color_jump_rgb"],100)
        b[::2,y:h,x:r] = 0
        self.assertGreater(rim_stats(b,s["roi"])["rim_temporal_flicker"],100)

    def test_darkening_liquid(self):
        s = task(5,0)
        a = fixture(5)
        for j,im in enumerate(a):
            im[345-int(j*1.4):347,170:310] = (180-j*1.7,5,2)
        self.assertTrue(measure(5,a,s)["roi_dynamics_ok"])

    def test_nonlocal_edit(self):
        a,b = fixture(5),fixture(5,1)
        b[:,:,:450] = 255
        s = task(5,1)
        m = edit(5,a,b,s,measure(5,b,s))
        self.assertFalse(m["locality_ok"])
        self.assertGreater(m["outside_changed_pct_gt10"],.05)
        self.assertGreater(m["outside_p95_err"],10)
        self.assertFalse(m["edit_applied"])

    def test_frozen_and_premature_wave(self):
        a = fixture(6)
        s = task(6,0)
        m = measure(6,a,s)
        self.assertTrue(m["physics_ok"],m)
        frozen = measure(6,np.broadcast_to(a[40],a.shape),s)
        self.assertEqual(frozen["active_motion_coverage"],0)
        self.assertFalse(frozen["causal_wave_monotonicity"])
        self.assertFalse(frozen["post_impact_sphere_continuity"])
        a[5:8,:,610:] = a[48,:,610:]
        self.assertFalse(measure(6,a,s)["no_premature_motion"])
        a[18:,:,:240] = a[18,:,:240]
        self.assertFalse(measure(6,a,s)["post_impact_sphere_continuity"])
        a[60] = 0
        self.assertLess(measure(6,a,s)["non_blank_ratio"],1)

    def test_rigid_body_contacts(self):
        # Independent separating-axis check of every pair at every substep.
        states,events = simulate()
        t,x,q = states[:,0],states[:,1],states[:,2:]
        self.assertEqual(len(events),7)
        self.assertTrue(np.all(np.diff(events)>0))
        self.assertTrue(np.all(np.diff(x[t<=events[0]])>0))
        self.assertTrue(np.all(np.diff(x[t>=events[0]])<0))
        for j,event in enumerate(events):
            self.assertTrue((q[t<=event,j] == 0).all())
            if j:
                self.assertAlmostEqual(q[np.searchsorted(t,event),j-1],CONTACT,places=11)
        normal = np.stack([np.cos(q),-np.sin(q)],-1)
        along = np.stack([np.sin(q),np.cos(q)],-1)
        foot = np.stack([PIVOTS,PIVOTS*0],-1)
        vertices = np.stack([foot+normal*0,foot-normal*W,foot+along*L,
                             foot-normal*W+along*L],axis=2)
        self.assertGreaterEqual(vertices[...,1].min(),-1e-12)
        self.assertGreaterEqual((vertices[...,0].min((1,2))-x-R).min(),-1e-12)
        for k in range(1,7):
            axes = np.stack([normal[:,k:],along[:,k:],normal[:,:-k],along[:,:-k]],axis=3)
            a,b = vertices[:,k:]@axes, vertices[:,:-k]@axes
            gaps = np.maximum(a.min(2)-b.max(2),b.min(2)-a.max(2))
            self.assertGreaterEqual(gaps.max(2).min(),-1e-12)
        depth = np.asarray(domino(0,True))
        self.assertGreater(np.unique(depth[225:320,250:269,0]).size,10)


class VLMJudgeTests(unittest.TestCase):
    def setUp(self):
        folder = Path.cwd() / "cache" / uuid.uuid4().hex
        folder.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, folder)
        self.enterContext(chdir(folder))
        self.job = dict(clip="after.mp4", before_clip="before.mp4", task="T-W1-01",
                        questions=["Can you read East?"], spec={"label": "East"})
        self.answer = '{"answers":[{"question_index":0,"score":2,"evidence_frames":[0,80],"observations":"East is legible."}]}'

    def test_blind_prompt(self):
        from .vlm_judge import build_prompt
        job = dict(self.job, clip="outputs/seed/T-W3-01_W4_V1.mp4",
                   before_clip=r"D:\private\W2\before.mp4",
                   spec={"brief": "W1 W2 W3 W4 W5 W6, North", "csv": "data.csv"},
                   questions=["Compare outputs/seed/T-W3-01_W4_V1.mp4 and " + r"D:\private\W2\before.mp4"])
        prompt = build_prompt(job, (0, 80))
        self.assertNotRegex(prompt, r"(?i)W[1-6]|\.mp4|data\.csv|private|outputs")
        self.assertIn("North", prompt)
        self.assertIn("BEFORE (V0)", prompt)
        self.assertIn("AFTER (V1)", prompt)

    def test_parser(self):
        from .vlm_judge import parse_answers
        self.assertEqual(parse_answers(self.answer, 1, (0, 80))[0]["score"], 2)
        self.assertEqual(parse_answers("Result {note}\n```json\n" + self.answer + "\n```", 1, (0, 80))[0]["score"], 2)
        self.assertIsNone(parse_answers(self.answer.replace('"score":2', '"score":null'), 1, (0, 80))[0]["score"])
        for malformed in ("{}", self.answer.replace('"score":2', '"score":true'),
                          self.answer.replace('0,80', '0,79'),
                          self.answer.replace('"question_index":0', '"question_index":1')):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                parse_answers(malformed, 1, (0, 80))

    def test_cache_hit_and_retry(self):
        from .vlm_judge import VLMJudge
        for key in ("clip", "before_clip"):
            Path(self.job[key]).write_bytes(key.encode())
        judge = VLMJudge("fal", "openai/gpt-4o", "test-key", "vlm")
        with patch("seed_bench.vlm_judge.frame_images", return_value=["data:frame"]) as images:
            with patch.object(judge, "request", side_effect=[
                ("malformed", {"cost": .01}), (self.answer, {"cost": .02}),
                (self.answer, {"cost": .02}),
            ]) as request:
                result = judge.judge(self.job)
                hit = judge.judge(self.job)
                self.assertAlmostEqual(result["usd_cost"], .03)
                self.assertEqual(hit["answers"], result["answers"])
                self.assertTrue(hit["cache_hit"])
                self.assertEqual(hit["usd_cost"], 0)
                self.assertEqual(request.call_count, 2)
                images.assert_called_once()
                Path(self.job["before_clip"]).write_bytes(b"new content")
                self.assertNotEqual(judge.judge(self.job)["cache_key"], result["cache_key"])

    def test_fal_request_payload(self):
        from .vlm_judge import VLMJudge
        judge = VLMJudge("fal", "openai/gpt-4o", "test-key", "vlm")
        with patch("seed_bench.vlm_judge.fal_client.SyncClient") as client:
            submit = client.return_value.subscribe
            submit.return_value = {"output": self.answer, "usage": {"cost": .02}}
            self.assertEqual(judge.request("blind", ["data:a", "data:b"]), (self.answer, {"cost": .02}))
            self.assertEqual(submit.call_args.args, ("openrouter/router/vision",))
            payload = submit.call_args.kwargs["arguments"]
            self.assertEqual(payload["image_urls"], ["data:a", "data:b"])
            self.assertEqual(payload["model"], "openai/gpt-4o")
            self.assertEqual(payload["prompt"], "blind")
            self.assertEqual(payload["temperature"], 0)
            self.assertTrue(payload["system_prompt"])

    def test_openai_request_payload(self):
        from .vlm_judge import VLMJudge
        for base, model in (("https://api.openai.com/v1", "gpt-4o"),
                            ("https://compatible.test/v1", "openai/gpt-4o")):
            with self.subTest(base=base), patch("seed_bench.vlm_judge.httpx.post") as post:
                judge = VLMJudge("openai", "openai/gpt-4o", "test-key", "vlm", base)
                post.return_value.json.return_value = {
                    "choices": [{"message": {"content": self.answer}}],
                    "usage": {"prompt_tokens": 100},
                }
                self.assertEqual(judge.request("blind", ["data:a", "data:b"]),
                                 (self.answer, {"prompt_tokens": 100}))
                self.assertEqual(post.call_args.args, (base + "/chat/completions",))
                self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer test-key")
                payload = post.call_args.kwargs["json"]
                self.assertEqual(payload["model"], model)
                self.assertEqual(payload["response_format"], {"type": "json_object"})
                self.assertEqual(payload["messages"][1]["content"], [
                    {"type": "text", "text": "blind"},
                    {"type": "image_url", "image_url": {"url": "data:a", "detail": "high"}},
                    {"type": "image_url", "image_url": {"url": "data:b", "detail": "high"}},
                ])


class ExpandedSuiteTests(unittest.TestCase):
    def workspace(self):
        # Avoid touching project outputs, caches, credentials or traces.
        folder = Path.cwd() / "seed_bench" / uuid.uuid4().hex
        folder.mkdir()
        self.addCleanup(shutil.rmtree,folder)
        self.enterContext(chdir(folder))

    def test_full_matrix_and_blind_rubrics(self):
        from .vlm_judge import FRAME_INDICES, build_prompt
        self.assertEqual(pilot.MATRIX,pilot.matrix())
        self.assertEqual(len(set(pilot.matrix("full"))),480)
        self.assertEqual(len(pilot.matrix("full",versions="pilot")),240)
        self.assertEqual(len(pilot.matrix("full","T-W1-02,T-W6-10")),15)
        for invalid,v in [("../T-W1-01",0),("T-W1-11",0),(0,0),(1,-1),(1,3)]:
            with self.assertRaises(ValueError):
                task(invalid,v)
        rows = []
        for key in pilot.TASKS:
            for v in range(3):
                s = task(key,v)
                self.assertEqual(s["brief"],s["full_brief"].split("\n\n",1)[0].strip())
                self.assertEqual(s["task_id"],key)
                self.assertEqual(s["version"],v)
                rows.append(dict(task=key,version=v,pipeline=1,status="ok",path=f"{key}_{v}.mp4"))
        jobs = pilot.prompts(rows)["jobs"]
        self.assertEqual(len(jobs),180)
        for job in jobs:
            self.assertEqual(len(job["questions"]),2+bool(job["version"]))
            prompt = build_prompt(job,FRAME_INDICES)
            self.assertNotRegex(prompt,r"(?i)W[1-6]|\.mp4|T-W|physics_params|literature|plate_seed")
            if job["version"]:
                self.assertIn(f"AFTER (V{job['version']})",prompt)
        jobs[0]["spec"]["injected"] = "prefixT-W3-04suffix"
        self.assertNotIn("T-W3-04",build_prompt(jobs[0],FRAME_INDICES))

    def test_legacy_cache_fingerprints(self):
        from .vlm_judge import FRAME_INDICES, build_prompt
        self.workspace()
        pilot.inputs()
        client = FalDiTClient(DiTConfig(dry_run=True))
        keys, rows = [], []
        for i,w,v in pilot.MATRIX:
            if w!=1:
                keys.append(pilot.generate(client,i,w,task(i,v)).cache_key)
            rows.append(dict(task=i,pipeline=w,version=v,status="ok",
                             path=f"outputs/seed/T-W{i}-01_W{w}_V{v}.mp4"))
        self.assertEqual(len(set(keys)),13)
        def fingerprint(items):
            return hashlib.sha256(json.dumps(items).encode()).hexdigest()
        # Ordered digests from the archived seed run. No API credentials required.
        self.assertEqual(fingerprint(keys),"d559756a0242caedb9502e6db5c38464b2fbf30b4ebb983d82b6a30ac43aa5eb")
        prompts = [build_prompt(j,FRAME_INDICES) for j in pilot.prompts(rows)["jobs"]]
        self.assertEqual(fingerprint(prompts),"3c071bb9e283b3eb56230d83cf618ad0cdf1f51f87f0bc55a4d451fa608497e3")

    def test_baseline_completion_all_tasks(self):
        for key in pilot.TASKS:
            with self.subTest(key=key):
                s = task(key)
                clip = fixture(key)
                self.assertEqual(clip.shape,(81,480,848,3))
                result = measure(key,clip,s,pilot.reference(key))
                json.dumps(result,allow_nan=False)
                self.assertTrue(result["task_valid"],result)
                del clip

    def test_judge_v2_image_labels(self):
        from . import vlm_judge
        job = dict(clip="new",before_clip="old",version=2)
        pixel = np.zeros((1,8,8,3),np.uint8)
        with patch.object(vlm_judge,"decode",return_value=pixel), \
             patch("PIL.ImageDraw.ImageDraw.text") as draw:
            vlm_judge.frame_images(job,[0])
            self.assertIn("BEFORE (V0)",draw.call_args_list[0].args[1])
            self.assertIn("AFTER (V2)",draw.call_args_list[1].args[1])

    def test_wrong_targets_and_appearance_only_motion(self):
        # Right endpoint geometry with the baseline hue is not a V2 edit.
        s = task("T-W4-03",2)
        clip = fixture(s["task_id"])
        m = measure(4,clip,s)
        self.assertTrue(m["endpoints_ok"])
        self.assertFalse(m["target_color_ok"])
        self.assertFalse(m["task_valid"])
        # Relighting the original trajectory must not satisfy a new launch speed.
        s = task("T-W6-04",2)
        base,wrong = fixture(s["task_id"]),fixture(s["task_id"],1)
        m = measure(6,wrong,s)
        self.assertFalse(edit(6,base,wrong,s,m)["edit_applied"])

    def test_missing_readout_and_unrelated_card_damage(self):
        key = "T-W3-03"
        clip = fixture(key,1)
        clip[18:65,372:430,50:310] = 0
        self.assertFalse(measure(key,clip,task(key,1))["task_valid"])
        key = "T-W5-04"
        s = task(key,2)
        clip = fixture(key,2)
        clip[:,122:165,524:760] = 0
        m = measure(key,clip,s)
        self.assertFalse(m["card_header_ok"])
        self.assertFalse(edit(key,fixture(key),clip,s,m)["edit_applied"])

    def test_versioned_controls(self):
        from PIL import Image
        self.workspace()
        for key in ("T-W4-07","T-W5-02","T-W6-04"):
            files = [pilot.inputs_for_task(key,v) for v in range(3)]
            for v,paths in enumerate(files):
                for path in paths.values():
                    self.assertTrue(path.name.startswith(f"{key}_V{v}_"))
                    self.assertTrue(path.is_file())
            names = list(files[0])
            for name in names:
                hashes = [hashlib.sha256(p[name].read_bytes()).hexdigest() for p in files]
                self.assertEqual(len(set(hashes)),{"last":3,"depth":2}.get(name,1))
            if "first" in names:
                for v,paths in enumerate(files):
                    with Image.open(paths["last"]) as im:
                        np.testing.assert_array_equal(im,frame(key,1,task(key,v)))
            if "mask" in names:
                mask = decode(files[0]["mask"],(352,352))
                self.assertGreater(mask[0,10,10,0],230)
                self.assertLess(mask[0,-2,8,0],15)

    def test_edits_and_counterexamples(self):
        for key in ("T-W1-10","T-W2-08","T-W3-03","T-W4-07","T-W5-06","T-W6-09"):
            base = fixture(key)
            for v in (1,2):
                with self.subTest(task=key,version=v):
                    s = task(key,v)
                    changed = fixture(key,v)
                    m = measure(key,changed,s)
                    result = edit(key,base,changed,s,m)
                    self.assertTrue(m["task_valid"],m)
                    self.assertTrue(result["edit_applied"],result)
                    for bad in (base,np.broadcast_to(changed[-1],changed.shape)):
                        self.assertFalse(edit(key,base,bad,s,measure(key,bad,s))["edit_applied"])
                    if "box" in s:
                        self.assertTrue(result["outside_identical"])
                        changed[:,:65] = 255
                        self.assertFalse(edit(key,base,changed,s,measure(key,changed,s))["edit_applied"])

    def test_encoded_local_edits(self):
        self.workspace()
        for key in ("T-W1-04","T-W3-03","T-W3-04","T-W5-04"):
            for v in range(3):
                with self.subTest(task=key,version=v):
                    path = Path("check.mp4")
                    pilot.code(key,v,path)
                    clip = decode(path)
                    s = task(key,v)
                    m = measure(key,clip,s)
                    self.assertTrue(m["task_valid"],m)
                    if v:
                        result = edit(key,base,clip,s,m)
                        self.assertGreater(result["outside_ssim"],.99)
                        self.assertTrue(result["edit_applied"],result)
                    else:
                        base = clip

    def test_isolated_full_runner(self):
        self.workspace()
        with patch("requests.post",side_effect=AssertionError), patch("requests.get",side_effect=AssertionError):
            pilot.run(suite="full",tasks="T-W4-02",versions="pilot")
        self.assertFalse(pilot.REPORT.with_suffix(".json").exists())
        data = json.loads(pilot.FULL_REPORT.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(len(data["runs"]),3)
        self.assertEqual(data["runs"][0]["metrics"]["task_valid"],True)
        self.assertEqual([r["status"] for r in data["runs"][1:]],["offline","offline"])
        self.assertTrue(pilot.manifest("full").exists())
        self.assertTrue(pilot.FULL_REPORT.with_suffix(".md").exists())

    def test_si_invariants_and_parameter_changes(self):
        from .render import simulate_task, depth_frame
        for j in range(1,11):
            key = f"T-W6-{j:02d}"
            original = simulate_task(task(key))[0]
            for v in (0,1,2):
                with self.subTest(task=key,version=v):
                    s = task(key,v)
                    p = s["physics_params"]
                    states,events,diag = simulate_task(s)
                    self.assertEqual(states.shape[0],81)
                    self.assertTrue(np.isfinite(states).all())
                    self.assertTrue(len(events)>0 and np.all(np.diff(events)>0))
                    self.assertLessEqual(events[-1],5)
                    self.assertEqual(np.allclose(states[:,:,:2],original[:,:,:2]),v!=2)
                    depth = np.asarray(depth_frame(.5,s))
                    self.assertTrue((depth[:,:,0]==depth[:,:,2]).all())
                    self.assertGreater(np.unique(depth).size,5)
                    x,y,vx,vy,q,omega = states.transpose(2,0,1)
                    g = p["gravity_m_s2"]
                    if j in (1,8):
                        self.assertEqual(len(events),p["count"])
                        dense = diag["dense"]
                        angles = dense[:,2:]
                        self.assertTrue(np.all(np.diff(dense[dense[:,0]>=events[0],1])<0))
                        width,length,_ = p["domino_size_m"]
                        self.assertGreaterEqual(angles.min(),-1e-12)
                        self.assertLessEqual(angles.max(),np.pi/2+1e-12)
                        # Independent separating axes of every neighboring pair.
                        normal = np.stack([np.cos(angles),-np.sin(angles)],-1)
                        axis = np.stack([np.sin(angles),np.cos(angles)],-1)
                        piv = diag["pivots_x"]
                        foot = np.stack([piv,np.zeros_like(piv)],-1)
                        vertices = np.stack([foot+normal*0,foot-normal*width,
                            foot+axis*length,foot-normal*width+axis*length],2)
                        self.assertGreaterEqual((vertices[...,0].min((1,2))-dense[:,1]-p["sphere_radius_m"]).min(),-1e-11)
                        for k in range(1,len(piv)):
                            directions = np.stack([normal[:,k:],axis[:,k:],normal[:,:-k],axis[:,:-k]],3)
                            left,right = vertices[:,:-k]@directions,vertices[:,k:]@directions
                            gap = np.maximum(left.min(2)-right.max(2),right.min(2)-left.max(2))
                            self.assertGreaterEqual(gap.max(2).min(),-1e-11)
                    elif j in (2,7):
                        length = p["length_m"]
                        np.testing.assert_allclose(np.hypot(x-diag["pivots_x"],y-diag["pivot_height"]),length,atol=1e-10)
                        energy = (.5*(vx*vx+vy*vy)+g*y).sum(1)
                        self.assertLess(np.ptp(energy),1e-9)
                        self.assertGreater(diag["period_s"],2*np.pi*np.sqrt(length/g))
                        if j==2:
                            self.assertTrue((np.count_nonzero(abs(vx)>1e-8,axis=1)<=1).all())
                            self.assertGreaterEqual(np.diff(x,axis=1).min(),2*p["radius_m"]-1e-10)
                    elif j==3:
                        self.assertAlmostEqual(diag["foot_speed_m_s"]**2,p["speed_m_s"]**2+
                            2*g*p["ramp_length_m"]*np.sin(p["incline_rad"])/(1+p["inertia_factor"]))
                        self.assertGreaterEqual(np.min(x[:,1]-x[:,0]),p["radius_m"]+p["block_size_m"][0]/2-1e-10)
                        self.assertTrue(np.all(vx[np.arange(81)/16<events[1],1]==0))
                    elif j in (5,9):
                        mass = diag["masses_kg"]
                        self.assertGreaterEqual(np.diff(x,axis=1).min(),2*p["radius_m"]-1e-10)
                        self.assertLess(np.ptp(vx@mass),1e-10)
                        if j==5:
                            self.assertEqual(len(events),3)
                            self.assertLess(np.ptp(vx**2@mass),1e-10)
                        else:
                            self.assertAlmostEqual(vx[-1,1]-vx[-1,0],p["restitution"]*vx[0,0])
                    else:
                        self.assertLess(np.ptp(vx),1e-10)
                        self.assertGreaterEqual(y.min(),p["radius_m"]-1e-10)
                        if j==4:
                            self.assertEqual(len(events),3)
                            self.assertAlmostEqual(np.diff(events)[1]/np.diff(events)[0],.72)
                        if j==6:
                            self.assertGreater(diag["wall_clearance_m"],0)
                            self.assertTrue(np.all((diag["impact_x_m"]>=p["pad_x_m"][0]) &
                                                   (diag["impact_x_m"]<=p["pad_x_m"][1])))
                        if j==10:
                            self.assertEqual(len(events),4)
                            self.assertGreater(diag["riser_clearance_m"],0)
                            treads = (diag["impact_x_m"]-p["first_edge_x_m"])//p["tread_width_m"]
                            np.testing.assert_array_equal(treads,np.arange(4))


if __name__ == "__main__":
    unittest.main()

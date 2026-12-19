import base64
import shutil
import subprocess
import unittest
import uuid
from contextlib import chdir
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from dit_api import (
    FalDiTClient,
    MiniMaxH3Client,
    MiniMaxH3Config,
    create_dit_client,
    resolve_dit_backend,
)
from dit_api.minimax_h3_client import align_h3_dim, align_h3_frames


def _make_mp4(path: Path, color: str = "blue") -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=64x64:d=0.25:r=20",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


class MiniMaxH3ClientTests(unittest.TestCase):
    def setUp(self):
        folder = Path.cwd() / "cache" / f"test_h3_{uuid.uuid4().hex}"
        folder.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, folder)
        self.enterContext(chdir(folder))
        self.cfg = MiniMaxH3Config(base_url="http://127.0.0.1:18090")
        self.client = MiniMaxH3Client(self.cfg)

    def test_proxy_boundaries(self):
        for host in ("localhost", "127.4.3.2", "[::1]", "10.1.2.3", "192.168.0.9",
                     "172.16.0.1", "172.31.255.255", "100.64.0.0", "100.127.255.255"):
            client = MiniMaxH3Client(MiniMaxH3Config(base_url=f"http://{host}:18090"))
            self.assertFalse(client._session.trust_env, host)
        for host in ("example.org", "localhost.example.org", "100.63.255.255", "100.128.0.0",
                     "172.15.1.1", "172.32.1.1", "127.0.0.1.example.org"):
            client = MiniMaxH3Client(MiniMaxH3Config(base_url=f"https://{host}"))
            self.assertTrue(client._session.trust_env, host)

    def test_alignment_helpers(self):
        self.assertEqual(align_h3_dim(848), 864)
        self.assertEqual(align_h3_dim(480), 480)
        self.assertEqual(align_h3_dim(352), 352)
        self.assertEqual(align_h3_frames(1), 5)
        self.assertEqual(align_h3_frames(5), 5)
        self.assertEqual(align_h3_frames(39), 39)
        self.assertEqual(align_h3_frames(56), 56)
        self.assertEqual(align_h3_frames(81), 73)

    def test_backend_resolution_and_factory(self):
        self.assertEqual(resolve_dit_backend("h3"), "minimax_h3")
        self.assertEqual(resolve_dit_backend("minimax_h3"), "minimax_h3")
        self.assertEqual(resolve_dit_backend("fal"), "fal")
        with self.assertRaises(ValueError):
            resolve_dit_backend("unknown_backend")

        h3_client = create_dit_client("minimax_h3", dry_run=True)
        self.assertIsInstance(h3_client, MiniMaxH3Client)
        self.assertTrue(h3_client.config.dry_run)

        fal_client = create_dit_client("fal", dry_run=True)
        self.assertIsInstance(fal_client, FalDiTClient)
        self.assertTrue(fal_client.config.dry_run)

    def test_dry_run_and_probe(self):
        dry = MiniMaxH3Client(MiniMaxH3Config(dry_run=True))
        res = dry.t2v("test prompt")
        self.assertEqual(res.dit_calls, 0)
        self.assertEqual(res.price_source, "dry")
        self.assertEqual(res.usd_cost, 0.0)

        with patch("requests.Session.get") as get:
            ok = Mock(status_code=200)
            ok.json.return_value = {"status": "ok", "gpu_id": 1, "phase2_ready": True}
            get.return_value = ok
            health = self.client.probe()
            self.assertEqual(health["gpu_id"], 1)
            self.assertEqual(self.client.status, {"health": [200]})

    def test_all_primitives_and_caching(self):
        # Create minimal valid local image and MP4 fixtures using seed_bench.render.encode
        img_a = Path("a.png")
        img_b = Path("b.png")
        Image.new("RGB", (64, 64), (20, 40, 80)).save(img_a)
        Image.new("RGB", (64, 64), (80, 40, 20)).save(img_b)

        sample_mp4 = Path("sample.mp4")
        _make_mp4(sample_mp4, "blue")
        mp4_bytes = sample_mp4.read_bytes()

        mask_mp4 = Path("mask.mp4")
        _make_mp4(mask_mp4, "white")

        calls = []

        def fake_post(url, json=None, headers=None, timeout=None):
            calls.append((url, json, timeout))
            resp = Mock(status_code=200)
            resp.json.return_value = {
                "status": "ok",
                "run_id": f"run_{len(calls)}",
                "output_path_or_url": f"/v1/artifacts/run_{len(calls)}/out.mp4",
                "wall_seconds": 1.2,
                "gpu_seconds": 1.0,
                "model": "minimax_h3_fl2va_pruned-Q4_K",
            }
            return resp

        def fake_get(url, headers=None, timeout=None):
            resp = Mock(status_code=200, content=mp4_bytes)
            return resp

        with patch("requests.Session.post", side_effect=fake_post), patch("requests.Session.get", side_effect=fake_get):
            # 1) T2V (W2) + cache hit on repeat
            r_t2v = self.client.t2v("ocean waves", extra_args={"seed": 7, "enable_prompt_expansion": False})
            self.assertFalse(r_t2v.cache_hit)
            self.assertEqual(r_t2v.dit_calls, 1)
            self.assertEqual(r_t2v.price_source, "local_h3")
            self.assertEqual(r_t2v.usd_cost, 0.0)
            self.assertTrue(Path(r_t2v.local_path).is_file())
            self.assertNotIn("enable_prompt_expansion", calls[0][1])

            r_t2v_cached = self.client.t2v("ocean waves", extra_args={"seed": 7, "enable_prompt_expansion": False})
            self.assertTrue(r_t2v_cached.cache_hit)
            self.assertEqual(r_t2v_cached.dit_calls, 0)

            # 2) T2I (W3) via 5-frame T2V -> extracts PNG
            r_t2i = self.client.t2i("mountain ridge", image_size={"width": 848, "height": 480}, seed=42)
            self.assertTrue(r_t2i.local_path.endswith(".png"))
            self.assertTrue(Path(r_t2i.local_path).is_file())
            self.assertEqual(calls[1][1]["frames"], 5)
            self.assertEqual(calls[1][1]["width"], 864)
            self.assertEqual(calls[1][1]["height"], 480)

            # 3) FL2V (W4)
            r_flf = self.client.i2v_flf("morph shape", img_a, last_frame=img_b, extra_args={"seed": 11})
            self.assertTrue(calls[2][0].endswith("/v1/video/fl2v"))
            self.assertEqual(base64.b64decode(calls[2][1]["init_img_b64"]), img_a.read_bytes())
            self.assertEqual(base64.b64decode(calls[2][1]["end_img_b64"]), img_b.read_bytes())
            self.assertFalse(r_flf.cache_hit)

            # 4) Ref2VA
            r_ref = self.client.ref2va("Using <Picture 1> and <Picture 2>", ref_images=[img_a, img_b])
            self.assertTrue(calls[3][0].endswith("/v1/video/ref2va"))
            self.assertEqual(len(calls[3][1]["ref_images_b64"]), 2)
            self.assertGreaterEqual(calls[3][2], 720.0)
            self.assertFalse(r_ref.cache_hit)

            # 5) Inpaint (W5)
            r_inp = self.client.v2v_inpaint_roi("cyan mist", sample_mp4, mask_mp4, extra_args={"seed": 5})
            self.assertTrue(calls[4][0].endswith("/v1/video/inpaint"))
            self.assertIn("source_video_b64", calls[4][1])
            self.assertIn("mask_video_b64", calls[4][1])
            self.assertFalse(r_inp.cache_hit)

            # 6) ControlNet / proxy_render (W6)
            r_ctl = self.client.v2v_control_full("dominoes", sample_mp4, extra_args={"seed": 9})
            self.assertTrue(calls[5][0].endswith("/v1/video/proxy_render"))
            self.assertIn("control_video_b64", calls[5][1])
            self.assertFalse(r_ctl.cache_hit)

        self.assertEqual(len(calls), 6)
        self.assertEqual(self.client.charges({"run_1"})["run_1"]["settled_usd"], 0.0)


if __name__ == "__main__":
    unittest.main()

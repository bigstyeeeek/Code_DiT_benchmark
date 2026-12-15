from __future__ import annotations

import subprocess
import requests
from PIL import Image
import hashlib
import json
import os
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import fal_client

from dotenv import load_dotenv


class BudgetExceededError(RuntimeError):
    """Raised when a DiT tool call would exceed the remaining USD budget."""


@dataclass
class DiTConfig:
    fal_key: str = field(default="", repr=False)
    fal_billing_key: str = field(default="", repr=False)
    model_t2i: str = "fal-ai/flux/schnell"
    model_t2v: str = "fal-ai/wan/v2.2-a14b/text-to-video/turbo"
    model_i2v_flf: str = "fal-ai/wan/v2.2-a14b/image-to-video/turbo"
    model_v2v_inpaint: str = "fal-ai/wan-vace-14b"
    model_v2v_control: str = "fal-ai/wan-vace-14b"
    model_matting: str = "fal-ai/bria/video/background-removal"
    output_dir: Path = field(default_factory=lambda: Path("./outputs"))
    cache_dir: Path = field(default_factory=lambda: Path("./cache/dit"))
    trace_file: Path = field(default_factory=lambda: Path("./traces/dit_trace.jsonl"))
    usd_budget: float = 5.0
    enable_cache: bool = True
    dry_run: bool = False

    @classmethod
    def from_env(cls, env_path: Optional[str | Path] = None) -> "DiTConfig":
        load_dotenv(dotenv_path=env_path, override=False)
        return cls(
            fal_billing_key=os.getenv("FAL_BILLING_KEY", "").strip(),
            fal_key=os.getenv("FAL_KEY", "").strip(),
            model_t2i=os.getenv("FAL_MODEL_T2I", "fal-ai/flux/schnell").strip(),
            model_t2v=os.getenv(
                "FAL_MODEL_T2V", "fal-ai/wan/v2.2-a14b/text-to-video/turbo"
            ).strip(),
            model_i2v_flf=os.getenv(
                "FAL_MODEL_I2V_FLF", "fal-ai/wan/v2.2-a14b/image-to-video/turbo"
            ).strip(),
            model_v2v_inpaint=os.getenv(
                "FAL_MODEL_V2V_INPAINT", "fal-ai/wan-vace-14b"
            ).strip(),
            model_v2v_control=os.getenv(
                "FAL_MODEL_V2V_CONTROL", "fal-ai/wan-vace-14b"
            ).strip(),
            model_matting=os.getenv(
                "FAL_MODEL_MATTING", "fal-ai/bria/video/background-removal"
            ).strip(),
            output_dir=Path(os.getenv("DIT_OUTPUT_DIR", "./outputs")),
            cache_dir=Path(os.getenv("DIT_CACHE_DIR", "./cache/dit")),
            trace_file=Path(os.getenv("DIT_TRACE_FILE", "./traces/dit_trace.jsonl")),
            usd_budget=float(os.getenv("DIT_USD_BUDGET", "5.0")),
            enable_cache=os.getenv("DIT_ENABLE_CACHE", "true").lower()
            in {"1", "true", "yes"},
            dry_run=os.getenv("DIT_DRY_RUN", "false").lower() in {"1", "true", "yes"},
        )


@dataclass
class DiTCallResult:
    primitive: str
    endpoint: str
    cache_key: str
    cache_hit: bool
    usd_cost: float
    dit_calls: int
    dit_pixels_frames: int
    cache_savings_usd: float
    local_path: str
    request_id: str
    price_source: str
    native_pixels_frames: int = 0
    estimated_usd: Optional[float] = None
    settled_usd: Optional[float] = None


def media_area(path):
    if path.suffix == ".png":
        with Image.open(path) as im:
            im.load()
            return im.width * im.height
    stream = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,nb_read_frames", "-of", "json", str(path)
    ]))["streams"][0]
    return stream["width"] * stream["height"] * int(stream["nb_read_frames"])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FalDiTClient:
    def __init__(self, config=None):
        self.config = config or DiTConfig.from_env()
        self.spent = 0
        self.prices = {}
        self.status = {}
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)

    def query(self, route, **params):
        if route not in ("usage", "pricing", "billing-events"):
            raise ValueError(route)
        codes = self.status[route] = []
        for key in dict.fromkeys([self.config.fal_billing_key, self.config.fal_key]):
            if not key:
                continue
            try:
                r = requests.get("https://api.fal.ai/v1/models/" + route,
                                 headers={"Authorization": "Key " + key},
                                 params=params, timeout=20, allow_redirects=False)
                codes.append(r.status_code)
                if r.status_code == 200:
                    return r.json()
            except requests.RequestException:
                codes.append("network_error")
        return {}

    def probe(self, endpoints):
        for row in self.query("pricing", endpoint_id=endpoints).get("prices", []):
            if row.get("currency") == "USD":
                self.prices[row["endpoint_id"]] = {
                    k: row.get(k) for k in ("unit", "unit_price", "currency")}
        # Aggregate usage includes unrelated requests. Never assign it to this run.
        return self.query("usage", endpoint_id=endpoints)

    def charges(self, ids):
        costs = {}
        if ids:
            for row in self.query("billing-events", request_id=list(ids)).get("billing_events", []):
                rid = row.get("request_id")
                if rid in ids:
                    if row.get("cost_total") is not None:
                        costs[rid] = dict(settled_usd=float(row["cost_total"]),
                                          price_source="cost_total")
                    elif row.get("cost_estimate_nano_usd") is not None:
                        costs.setdefault(rid, dict(
                            estimated_usd=float(row["cost_estimate_nano_usd"]) / 1e9,
                            price_source="cost_estimate_nano_usd"))
        return costs

    def quote(self, endpoint, args):
        # Published 480p tariffs, with VACE billed at a fixed 16 frames per unit.
        unit = self.prices.get(endpoint, {})
        rate = float(unit.get("unit_price") or 0)
        if endpoint == DiTConfig.model_t2i:
            size = args["image_size"]
            mp = math.ceil(size["width"] * size["height"] / 1e6) if isinstance(size, dict) else 2
            return (rate or .003) * mp * args.get("num_images", 1)
        if endpoint in (DiTConfig.model_t2v, DiTConfig.model_i2v_flf):
            return {"480p": .05, "580p": .075, "720p": .10}[args["resolution"]]
        if endpoint == DiTConfig.model_v2v_control:
            return {"480p": .04, "580p": .06, "720p": .08}[args["resolution"]] * args["num_frames"] / 16
        if rate and unit["unit"] in ("video", "image"):
            return rate
        raise ValueError("No verified tariff for this endpoint")

    def _invoke(self, primitive, endpoint, args):
        args = {k: v for k, v in args.items() if v is not None}
        files = {k: Path(v) for k, v in args.items()
                 if k.endswith("_url") and not str(v).startswith(("https://", "http://"))}
        canonical = {**args, **{k: digest(v) for k, v in files.items()}}
        key = hashlib.sha256(json.dumps([endpoint, canonical], sort_keys=True).encode()).hexdigest()
        c = self.config
        base = c.cache_dir / key
        path = base.with_suffix(".png" if primitive == "t2i" else ".mp4")
        meta = base.with_suffix(".json")
        pending = base.with_suffix(".pending")
        price = self.quote(endpoint, args)
        if c.enable_cache and meta.exists() and path.exists():
            saved = json.loads(meta.read_text())
            if saved["sha256"] == digest(path):
                return DiTCallResult(primitive, endpoint, key, True, 0, 0, 0,
                                     price, str(path), saved["id"], "cache",
                                     saved["dit_pixels_frames"], 0., 0.)
        if c.dry_run:
            return DiTCallResult(primitive, endpoint, key, False, 0, 0, 0, 0, "", "", "dry")
        if not c.fal_key:
            raise RuntimeError("Missing FAL_KEY")
        if self.spent + price > c.usd_budget:
            raise BudgetExceededError("USD estimate exceeds budget")
        sdk = fal_client.SyncClient(key=c.fal_key)
        resumed = pending.exists()
        if resumed:
            rid = pending.read_text()
            if not rid:
                raise RuntimeError("Unknown submission state. Reconcile before retry.")
        else:
            for k, v in files.items():
                args[k] = sdk.upload_file(str(v))
            pending.touch(exist_ok=False)
            response = requests.post("https://queue.fal.run/" + endpoint, json=args,
                                     headers={"Authorization": "Key " + c.fal_key},
                                     timeout=45, allow_redirects=False)
            if response.status_code in (400, 401, 403, 404, 422, 429):
                pending.unlink()
            response.raise_for_status()
            rid = response.json()["request_id"]
            pending.write_text(rid)
        self.spent += price
        result = sdk.get_handle(endpoint, rid).get()
        media = result["images"][0] if primitive == "t2i" else result["video"]
        r = requests.get(media["url"], timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
        area = media_area(path)
        record = dict(id=rid, sha256=digest(path), endpoint=endpoint,
                      estimated_usd=price, dit_pixels_frames=area, key=key)
        meta.write_text(json.dumps(record))
        pending.unlink()
        c.trace_file.parent.mkdir(parents=True, exist_ok=True)
        with c.trace_file.open("a") as log:
            log.write(json.dumps(record) + "\n")
        return DiTCallResult(primitive, endpoint, key, False, price, int(not resumed),
                             area, 0, str(path), rid, "tariff", area, price)

    def t2i(self, prompt, *, image_size="landscape_16_9", seed=None, endpoint=None, extra_args=None, **kw):
        return self._invoke("t2i", endpoint or self.config.model_t2i,
                            dict(prompt=prompt, seed=seed, image_size=image_size,
                                 output_format="png") | (extra_args or {}))

    def t2v(self, prompt, *, aspect_ratio="16:9", endpoint=None, extra_args=None, **kw):
        return self._invoke("t2v", endpoint or self.config.model_t2v,
                            dict(prompt=prompt, aspect_ratio=aspect_ratio, resolution="480p")
                            | (extra_args or {}))

    def i2v_flf(self, prompt, first_frame, *, last_frame=None, endpoint=None, extra_args=None, **kw):
        return self._invoke("i2v_flf", endpoint or self.config.model_i2v_flf,
                            dict(prompt=prompt, image_url=first_frame, end_image_url=last_frame,
                                 resolution="480p") | (extra_args or {}))

    def _vace(self, prompt, video, mask, endpoint, extra_args):
        mode = "inpainting" if mask else "depth"
        return self._invoke("v2v_inpaint_roi" if mask else "v2v_control_full", endpoint,
                            dict(prompt=prompt, video_url=video, mask_video_url=mask, task=mode,
                                 preprocess=False, resolution="480p", num_frames=81,
                                 frames_per_second=16, enable_auto_downsample=False)
                            | (extra_args or {}))

    def v2v_inpaint_roi(self, prompt, video, mask_video, *, endpoint=None, extra_args=None, **kw):
        return self._vace(prompt, video, mask_video, endpoint or self.config.model_v2v_inpaint, extra_args)

    def v2v_control_full(self, prompt, control_video, *, endpoint=None, extra_args=None, **kw):
        return self._vace(prompt, control_video, None, endpoint or self.config.model_v2v_control, extra_args)

    def video_matting(self, video, *, endpoint=None, extra_args=None, **kw):
        return self._invoke("video_matting", endpoint or self.config.model_matting,
                            dict(video_url=video) | (extra_args or {}))


if __name__ == "__main__":
    client = FalDiTClient(DiTConfig(dry_run=True))
    assert client.t2i("check").dit_calls == 0
    print("Dry run OK")

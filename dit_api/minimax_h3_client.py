from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import requests
from ipaddress import ip_address, ip_network
from urllib.parse import urlsplit
from dotenv import load_dotenv

from .fal_client_wrapper import DiTCallResult, DiTConfig, FalDiTClient, digest, media_area


def align_h3_dim(value: int, minimum: int = 64) -> int:
    """Align width/height to MiniMax-H3's 32-pixel multiple constraint (round half up)."""
    return max(minimum, ((int(value) + 16) // 32) * 32)


def align_h3_frames(value: int) -> int:
    """Align frame count to MiniMax-H3's 17k + 5 video VAE grid (5, 22, 39, 56, 73, ...)."""
    if value <= 5:
        return 5
    k = max(0, int(round((value - 5) / 17)))
    return 17 * k + 5


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class MiniMaxH3Config:
    base_url: str = "http://127.0.0.1:18090"
    api_key: str = field(default="", repr=False)
    # Phase 1 defaults (sd-cli on server39 GPU 1)
    width: int = 864
    height: int = 480
    frames: int = 56
    steps: int = 20
    fps: int = 24
    # Phase 2 defaults (ComfyUI ControlNet 2.0 / Inpaint on server39 GPU 1)
    phase2_width: int = 640
    phase2_height: int = 384
    phase2_frames: int = 39
    phase2_steps: int = 16
    with_audio: bool = True
    contact_sheet: bool = True
    timeout_s: float = 480.0
    # Model endpoint labels (compatible with seed_bench.pilot.MODELS)
    model_t2i: str = "minimax-h3:/v1/video/t2v#frame0"
    model_t2v: str = "minimax-h3:/v1/video/t2v"
    model_i2v_flf: str = "minimax-h3:/v1/video/fl2v"
    model_v2v_inpaint: str = "minimax-h3:/v1/video/inpaint"
    model_v2v_control: str = "minimax-h3:/v1/video/proxy_render"
    model_ref2va: str = "minimax-h3:/v1/video/ref2va"
    # Shared harness paths & flags
    output_dir: Path = field(default_factory=lambda: Path("./outputs"))
    cache_dir: Path = field(default_factory=lambda: Path("./cache/dit"))
    trace_file: Path = field(default_factory=lambda: Path("./traces/dit_trace.jsonl"))
    usd_budget: float = 5.0
    enable_cache: bool = True
    dry_run: bool = False

    @classmethod
    def from_env(cls, env_path: Optional[str | Path] = None) -> "MiniMaxH3Config":
        load_dotenv(dotenv_path=env_path, override=False)
        base_url = os.getenv("MINIMAX_H3_BASE_URL", "http://127.0.0.1:18090").strip().rstrip("/")
        api_key = (os.getenv("MINIMAX_H3_API_KEY") or os.getenv("H3_API_KEY") or "").strip()
        return cls(
            base_url=base_url or "http://127.0.0.1:18090",
            api_key=api_key,
            width=align_h3_dim(int(os.getenv("MINIMAX_H3_WIDTH", "864"))),
            height=align_h3_dim(int(os.getenv("MINIMAX_H3_HEIGHT", "480"))),
            frames=align_h3_frames(int(os.getenv("MINIMAX_H3_FRAMES", "56"))),
            steps=int(os.getenv("MINIMAX_H3_STEPS", "20")),
            fps=int(os.getenv("MINIMAX_H3_FPS", "24")),
            phase2_width=align_h3_dim(int(os.getenv("MINIMAX_H3_PHASE2_WIDTH", "640"))),
            phase2_height=align_h3_dim(int(os.getenv("MINIMAX_H3_PHASE2_HEIGHT", "384"))),
            phase2_frames=align_h3_frames(int(os.getenv("MINIMAX_H3_PHASE2_FRAMES", "39"))),
            phase2_steps=int(os.getenv("MINIMAX_H3_PHASE2_STEPS", "16")),
            with_audio=_env_bool("MINIMAX_H3_WITH_AUDIO", True),
            contact_sheet=_env_bool("MINIMAX_H3_CONTACT_SHEET", True),
            timeout_s=float(os.getenv("MINIMAX_H3_TIMEOUT", "480")),
            output_dir=Path(os.getenv("DIT_OUTPUT_DIR", "./outputs")),
            cache_dir=Path(os.getenv("MINIMAX_H3_CACHE_DIR", os.getenv("DIT_CACHE_DIR", "./cache/dit"))),
            trace_file=Path(os.getenv("DIT_TRACE_FILE", "./traces/dit_trace.jsonl")),
            usd_budget=float(os.getenv("DIT_USD_BUDGET", "5.0")),
            enable_cache=_env_bool("DIT_ENABLE_CACHE", True),
            dry_run=_env_bool("DIT_DRY_RUN", False),
        )


def _extract_first_frame_png(mp4_bytes: bytes, out_png: Path) -> None:
    """Decode the first frame of an MP4 clip into a PNG file using ffmpeg."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(mp4_bytes)
        tmp_path = Path(tmp.name)
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(tmp_path),
                "-frames:v",
                "1",
                str(out_png),
            ],
            check=True,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def _encode_b64_file(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _clean_extra_args(extra_args: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Filter out fal-only keys (e.g. enable_prompt_expansion) while keeping H3 options."""
    if not extra_args:
        return {}
    ignored = {"enable_prompt_expansion"}
    out: dict[str, Any] = {}
    for k, v in extra_args.items():
        if k in ignored or v is None:
            continue
        out[k] = v
    return out


_DIRECT_NETWORKS = tuple(map(ip_network, (
    "127.0.0.0/8", "::1/128", "10.0.0.0/8", "192.168.0.0/16", "172.16.0.0/12", "100.64.0.0/10",
)))


def _should_bypass_proxy(base_url: str) -> bool:
    host = (urlsplit(base_url).hostname or "").rstrip(".")
    if host == "localhost":
        return True
    try:
        address = ip_address(host)
    except ValueError:
        return False
    return any(address in network for network in _DIRECT_NETWORKS)


class MiniMaxH3Client:
    """HTTP client for the lab MiniMax-H3 unified gateway (server39 GPU 1, port 18090).

    Implements the same primitive interface as FalDiTClient (`t2i`, `t2v`, `i2v_flf`,
    `v2v_inpaint_roi`, `v2v_control_full`, `probe`, `charges`) plus H3-native `health`,
    `i2v`, and `ref2va`.
    """

    def __init__(self, config: Optional[MiniMaxH3Config] = None):
        self.config = config or MiniMaxH3Config.from_env()
        self._session = requests.Session()
        self._session.trust_env = not _should_bypass_proxy(self.config.base_url)
        self.spent = 0.0
        self.prices: dict[str, Any] = {}
        self.status: dict[str, list[Any]] = {}
        self.config.cache_dir.mkdir(parents=True, exist_ok=True)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def health(self, timeout: float = 10.0) -> dict[str, Any]:
        url = f"{self.config.base_url}/health"
        r = self._session.get(url, headers=self._headers(), timeout=timeout)
        r.raise_for_status()
        return r.json()

    def probe(self, endpoints: Sequence[str] = ()) -> dict[str, Any]:
        codes = self.status["health"] = []
        try:
            r = self._session.get(
                f"{self.config.base_url}/health",
                headers=self._headers(),
                timeout=10,
            )
            codes.append(r.status_code)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            codes.append("network_error")
        return {}

    def charges(self, ids: Any) -> dict[str, Any]:
        # Local lab GPU inference incurs $0 API spend.
        return {
            rid: dict(settled_usd=0.0, price_source="local_h3")
            for rid in (ids or ())
        }

    def _download_artifact(self, output_path_or_url: str, timeout: float = 120.0) -> bytes:
        if output_path_or_url.startswith(("http://", "https://")):
            url = output_path_or_url
        else:
            rel = output_path_or_url if output_path_or_url.startswith("/") else f"/{output_path_or_url}"
            url = f"{self.config.base_url}{rel}"
        headers = {"Authorization": f"Bearer {self.config.api_key}"} if self.config.api_key else {}
        r = self._session.get(url, headers=headers, timeout=timeout)
        r.raise_for_status()
        return r.content

    def _invoke(
        self,
        primitive: str,
        route: str,
        payload: dict[str, Any],
        *,
        file_fields: Optional[dict[str, Path]] = None,
        file_list_fields: Optional[dict[str, list[Path]]] = None,
        endpoint_label: Optional[str] = None,
        timeout: Optional[float] = None,
        extract_first_frame: bool = False,
    ) -> DiTCallResult:
        payload = {k: v for k, v in payload.items() if v is not None}
        file_fields = file_fields or {}
        file_list_fields = file_list_fields or {}

        endpoint = endpoint_label or f"minimax-h3:{route}"
        canonical: dict[str, Any] = dict(payload)
        for k, p in file_fields.items():
            canonical[k] = digest(p)
        for k, paths in file_list_fields.items():
            canonical[k] = [digest(p) for p in paths]

        key = hashlib.sha256(
            json.dumps([endpoint, canonical], sort_keys=True).encode("utf-8")
        ).hexdigest()

        c = self.config
        base = c.cache_dir / key
        path = base.with_suffix(".png" if extract_first_frame else ".mp4")
        meta = base.with_suffix(".json")

        if c.enable_cache and meta.exists() and path.exists():
            saved = json.loads(meta.read_text(encoding="utf-8"))
            if saved.get("sha256") == digest(path):
                return DiTCallResult(
                    primitive=primitive,
                    endpoint=endpoint,
                    cache_key=key,
                    cache_hit=True,
                    usd_cost=0.0,
                    dit_calls=0,
                    dit_pixels_frames=0,
                    cache_savings_usd=0.0,
                    local_path=str(path),
                    request_id=saved["id"],
                    price_source="cache",
                    native_pixels_frames=saved["dit_pixels_frames"],
                    estimated_usd=0.0,
                    settled_usd=0.0,
                )

        if c.dry_run:
            return DiTCallResult(
                primitive=primitive,
                endpoint=endpoint,
                cache_key=key,
                cache_hit=False,
                usd_cost=0.0,
                dit_calls=0,
                dit_pixels_frames=0,
                cache_savings_usd=0.0,
                local_path="",
                request_id="",
                price_source="dry",
                native_pixels_frames=0,
                estimated_usd=0.0,
                settled_usd=0.0,
            )

        body = dict(payload)
        for k, p in file_fields.items():
            body[k] = _encode_b64_file(p)
        for k, paths in file_list_fields.items():
            body[k] = [_encode_b64_file(p) for p in paths]

        resp = self._session.post(
            f"{c.base_url}{route}",
            json=body,
            headers=self._headers(),
            timeout=timeout or c.timeout_s,
        )
        resp.raise_for_status()
        out = resp.json()

        artifact_url = out.get("output_path_or_url") or (out.get("artifact_urls") or {}).get("mp4")
        if not artifact_url:
            raise RuntimeError(f"MiniMax-H3 response missing output_path_or_url: {out}")

        mp4_bytes = self._download_artifact(artifact_url)
        if extract_first_frame:
            _extract_first_frame_png(mp4_bytes, path)
        else:
            path.write_bytes(mp4_bytes)

        rid = str(out.get("run_id") or key[:16])
        area = media_area(path)
        record = dict(
            id=rid,
            sha256=digest(path),
            endpoint=endpoint,
            backend="minimax_h3",
            estimated_usd=0.0,
            dit_pixels_frames=area,
            key=key,
            wall_seconds=out.get("wall_seconds"),
            gpu_seconds=out.get("gpu_seconds"),
            model=out.get("model"),
            metrics=out.get("metrics"),
        )
        meta.write_text(json.dumps(record), encoding="utf-8")
        c.trace_file.parent.mkdir(parents=True, exist_ok=True)
        with c.trace_file.open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")

        return DiTCallResult(
            primitive=primitive,
            endpoint=endpoint,
            cache_key=key,
            cache_hit=False,
            usd_cost=0.0,
            dit_calls=1,
            dit_pixels_frames=area,
            cache_savings_usd=0.0,
            local_path=str(path),
            request_id=rid,
            price_source="local_h3",
            native_pixels_frames=area,
            estimated_usd=0.0,
            settled_usd=0.0,
        )

    def t2i(
        self,
        prompt: str,
        *,
        image_size: Any = "landscape_16_9",
        seed: Optional[int] = None,
        endpoint: Optional[str] = None,
        extra_args: Optional[dict[str, Any]] = None,
        **kw: Any,
    ) -> DiTCallResult:
        """Synthesize a still plate via a minimal 5-frame MiniMax-H3 T2V clip and extract frame 0."""
        w, h = self.config.width, self.config.height
        if isinstance(image_size, dict):
            w = align_h3_dim(int(image_size.get("width", w)))
            h = align_h3_dim(int(image_size.get("height", h)))
        payload: dict[str, Any] = {
            "prompt": prompt,
            "width": w,
            "height": h,
            "frames": 5,
            "steps": self.config.steps,
            "fps": self.config.fps,
            "seed": 42 if seed is None else int(seed),
            "with_audio": False,
            "contact_sheet": False,
        }
        payload.update(_clean_extra_args(extra_args))
        payload["width"] = align_h3_dim(int(payload["width"]))
        payload["height"] = align_h3_dim(int(payload["height"]))
        payload["frames"] = align_h3_frames(int(payload["frames"]))
        return self._invoke(
            "t2i",
            "/v1/video/t2v",
            payload,
            endpoint_label=endpoint or self.config.model_t2i,
            extract_first_frame=True,
        )

    def t2v(
        self,
        prompt: str,
        *,
        aspect_ratio: str = "16:9",
        endpoint: Optional[str] = None,
        extra_args: Optional[dict[str, Any]] = None,
        **kw: Any,
    ) -> DiTCallResult:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "width": self.config.width,
            "height": self.config.height,
            "frames": self.config.frames,
            "steps": self.config.steps,
            "fps": self.config.fps,
            "with_audio": self.config.with_audio,
            "contact_sheet": self.config.contact_sheet,
        }
        payload.update(_clean_extra_args(extra_args))
        payload["width"] = align_h3_dim(int(payload["width"]))
        payload["height"] = align_h3_dim(int(payload["height"]))
        payload["frames"] = align_h3_frames(int(payload["frames"]))
        return self._invoke(
            "t2v",
            "/v1/video/t2v",
            payload,
            endpoint_label=endpoint or self.config.model_t2v,
        )

    def i2v(
        self,
        prompt: str,
        first_frame: str | Path,
        *,
        endpoint: Optional[str] = None,
        extra_args: Optional[dict[str, Any]] = None,
        **kw: Any,
    ) -> DiTCallResult:
        return self.i2v_flf(
            prompt,
            first_frame,
            last_frame=None,
            endpoint=endpoint or "minimax-h3:/v1/video/i2v",
            extra_args=extra_args,
            **kw,
        )

    def i2v_flf(
        self,
        prompt: str,
        first_frame: str | Path,
        *,
        last_frame: Optional[str | Path] = None,
        endpoint: Optional[str] = None,
        extra_args: Optional[dict[str, Any]] = None,
        **kw: Any,
    ) -> DiTCallResult:
        route = "/v1/video/fl2v" if last_frame is not None else "/v1/video/i2v"
        payload: dict[str, Any] = {
            "prompt": prompt,
            "width": self.config.width,
            "height": self.config.height,
            "frames": self.config.frames,
            "steps": self.config.steps,
            "fps": self.config.fps,
            "with_audio": self.config.with_audio,
            "contact_sheet": self.config.contact_sheet,
        }
        payload.update(_clean_extra_args(extra_args))
        payload["width"] = align_h3_dim(int(payload["width"]))
        payload["height"] = align_h3_dim(int(payload["height"]))
        payload["frames"] = align_h3_frames(int(payload["frames"]))
        files: dict[str, Path] = {"init_img_b64": Path(first_frame)}
        if last_frame is not None:
            files["end_img_b64"] = Path(last_frame)
        return self._invoke(
            "i2v_flf",
            route,
            payload,
            file_fields=files,
            endpoint_label=endpoint or (self.config.model_i2v_flf if last_frame else "minimax-h3:/v1/video/i2v"),
        )

    def ref2va(
        self,
        prompt: str,
        *,
        ref_images: Optional[Sequence[str | Path]] = None,
        ref_video: Optional[str] = None,
        ref_audio: Optional[str] = None,
        endpoint: Optional[str] = None,
        extra_args: Optional[dict[str, Any]] = None,
        **kw: Any,
    ) -> DiTCallResult:
        """Multi-image / video / audio subject-consistent generation (Ref2VA).

        Prompt should reference <Picture 1>, <Picture 2>, <Video 1>, <Audio 1>.
        """
        payload: dict[str, Any] = {
            "prompt": prompt,
            "width": self.config.width,
            "height": self.config.height,
            "frames": self.config.frames,
            "steps": self.config.steps,
            "fps": self.config.fps,
            "with_audio": self.config.with_audio,
            "contact_sheet": self.config.contact_sheet,
            "ref_video": ref_video,
            "ref_audio": ref_audio,
        }
        payload.update(_clean_extra_args(extra_args))
        payload["width"] = align_h3_dim(int(payload["width"]))
        payload["height"] = align_h3_dim(int(payload["height"]))
        payload["frames"] = align_h3_frames(int(payload["frames"]))
        file_lists: dict[str, list[Path]] = {}
        if ref_images:
            file_lists["ref_images_b64"] = [Path(p) for p in ref_images]
        return self._invoke(
            "ref2va",
            "/v1/video/ref2va",
            payload,
            file_list_fields=file_lists,
            endpoint_label=endpoint or self.config.model_ref2va,
            timeout=max(self.config.timeout_s, 720.0),
        )

    def v2v_inpaint_roi(
        self,
        prompt: str,
        video: str | Path,
        mask_video: Optional[str | Path] = None,
        *,
        mask_image: Optional[str | Path] = None,
        mask_box: Optional[Sequence[float]] = None,
        endpoint: Optional[str] = None,
        extra_args: Optional[dict[str, Any]] = None,
        **kw: Any,
    ) -> DiTCallResult:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "width": self.config.phase2_width,
            "height": self.config.phase2_height,
            "frames": self.config.phase2_frames,
            "steps": self.config.phase2_steps,
            "fps": self.config.fps,
            "contact_sheet": self.config.contact_sheet,
        }
        if mask_box is not None:
            payload["mask_box"] = list(mask_box)
        payload.update(_clean_extra_args(extra_args))
        payload["width"] = align_h3_dim(int(payload["width"]))
        payload["height"] = align_h3_dim(int(payload["height"]))
        payload["frames"] = align_h3_frames(int(payload["frames"]))

        files: dict[str, Path] = {"source_video_b64": Path(video)}
        if mask_video is not None:
            files["mask_video_b64"] = Path(mask_video)
        elif mask_image is not None:
            files["mask_image_b64"] = Path(mask_image)
        elif "mask_box" not in payload:
            raise ValueError("v2v_inpaint_roi requires mask_video, mask_image, or mask_box")

        return self._invoke(
            "v2v_inpaint_roi",
            "/v1/video/inpaint",
            payload,
            file_fields=files,
            endpoint_label=endpoint or self.config.model_v2v_inpaint,
        )

    def v2v_control_full(
        self,
        prompt: str,
        control_video: str | Path,
        *,
        control_preprocess: str = "none",
        strength: float = 1.0,
        start_percent: float = 0.0,
        end_percent: float = 1.0,
        endpoint: Optional[str] = None,
        extra_args: Optional[dict[str, Any]] = None,
        **kw: Any,
    ) -> DiTCallResult:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "control_preprocess": control_preprocess,
            "strength": float(strength),
            "start_percent": float(start_percent),
            "end_percent": float(end_percent),
            "width": self.config.phase2_width,
            "height": self.config.phase2_height,
            "frames": self.config.phase2_frames,
            "steps": self.config.phase2_steps,
            "fps": self.config.fps,
            "contact_sheet": self.config.contact_sheet,
        }
        payload.update(_clean_extra_args(extra_args))
        payload["width"] = align_h3_dim(int(payload["width"]))
        payload["height"] = align_h3_dim(int(payload["height"]))
        payload["frames"] = align_h3_frames(int(payload["frames"]))
        return self._invoke(
            "v2v_control_full",
            "/v1/video/proxy_render",
            payload,
            file_fields={"control_video_b64": Path(control_video)},
            endpoint_label=endpoint or self.config.model_v2v_control,
        )


def resolve_dit_backend(backend: Optional[str] = None, env_path: Optional[str | Path] = None) -> str:
    load_dotenv(dotenv_path=env_path, override=False)
    raw = (backend or os.getenv("DIT_BACKEND", "fal")).strip().lower()
    if raw in {"h3", "minimax", "minimax_h3", "minimax-h3"}:
        return "minimax_h3"
    if raw in {"fal", "fal.ai", "fal_ai"}:
        return "fal"
    raise ValueError(f"Unsupported DIT_BACKEND: {raw!r} (expected 'fal' or 'minimax_h3')")


def create_dit_client(
    backend: Optional[str] = None,
    env_path: Optional[str | Path] = None,
    *,
    dry_run: Optional[bool] = None,
) -> FalDiTClient | MiniMaxH3Client:
    selected = resolve_dit_backend(backend, env_path=env_path)
    if selected == "minimax_h3":
        cfg = MiniMaxH3Config.from_env(env_path)
        if dry_run is not None:
            cfg.dry_run = dry_run
        return MiniMaxH3Client(cfg)
    cfg = DiTConfig.from_env(env_path)
    if dry_run is not None:
        cfg.dry_run = dry_run
    return FalDiTClient(cfg)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check local MiniMax-H3 HTTP gateway configuration.")
    parser.add_argument("--env", default=".env", help="Path to .env file (default: .env)")
    parser.add_argument("--base-url", default=None, help="Override MINIMAX_H3_BASE_URL")
    parser.add_argument("--dry-run", action="store_true", help="Run a local dry-run check without network calls")
    args = parser.parse_args()

    cfg = MiniMaxH3Config.from_env(args.env)
    if args.base_url:
        cfg.base_url = args.base_url.rstrip("/")
    if args.dry_run:
        cfg.dry_run = True
        client = MiniMaxH3Client(cfg)
        res = client.t2v("dry run check")
        assert res.dit_calls == 0 and res.price_source == "dry"
        print(f"MiniMax-H3 dry run OK (base_url={cfg.base_url})")
        return 0

    client = MiniMaxH3Client(cfg)
    try:
        info = client.health()
    except requests.RequestException as exc:
        print(f"MiniMax-H3 unreachable at {cfg.base_url}/health: {exc}")
        print("Hint: start the SSH tunnel first:")
        print("  ssh -J <jumpUser>@10.81.129.61 -L 18090:127.0.0.1:18090 badcode@192.168.162.39 -N")
        print("  # or if ~/.ssh/config has server39:")
        print("  ssh -L 18090:127.0.0.1:18090 server39 -N")
        return 1
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Frame-accurate media I/O. Only generators may request normalization."""
import base64
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def probe_video(path):
    raw = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate:frame=best_effort_timestamp_time",
        "-of", "json", str(Path(path).resolve())])
    info = json.loads(raw)
    if not info.get("streams") or not info.get("frames"):
        raise ValueError("No video frames")
    stream = info["streams"][0]
    ts = np.array([float(f.get("best_effort_timestamp_time", "nan")) for f in info["frames"]])
    with open(path, "rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    fps = float(Fraction(stream["avg_frame_rate"]))
    return dict(width=stream["width"], height=stream["height"], frames=len(ts),
                fps=fps, sha256=digest,
                cfr=bool(np.allclose(np.diff(ts), 1/fps, atol=1e-5)))


def decode_video(path, target_size=None, target_frames=None, normalize=False, fps=None):
    meta = probe_video(path)
    size = meta["width"], meta["height"]
    target_size = tuple(target_size or size)
    if not normalize and (size != target_size or not meta["cfr"]
                          or (target_frames is not None and meta["frames"] != target_frames)
                          or (fps is not None and abs(meta["fps"]-fps) > .001)):
        raise ValueError(f"Invalid delivery specification: {meta}")
    w, h = target_size
    data = subprocess.check_output([
        "ffmpeg", "-v", "error", "-xerror", "-noautorotate", "-i", str(Path(path).resolve()),
        "-map", "0:v:0", "-vf", f"scale={w}:{h}:flags=lanczos", "-fps_mode", "passthrough",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    frames = np.frombuffer(data, np.uint8).reshape(-1, h, w, 3)
    if not len(frames) or len(frames) != meta["frames"]:
        raise ValueError("Inconsistent decoded frame count")
    if normalize and target_frames and len(frames) != target_frames:
        frames = frames[np.linspace(0, len(frames)-1, target_frames).round().astype(int)]
    return frames, meta  # metadata always describes the input file


def encode_video(path, pil_images, size, fps=24, *, crf=14):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    args = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "%dx%d" % size, "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
            "-crf", str(crf), "-pix_fmt", "yuv444p" if any(d % 2 for d in size) else "yuv420p", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        with proc.stdin:
            for im in pil_images:
                if isinstance(im, np.ndarray):
                    im = Image.fromarray(im)
                if im.size != size:
                    raise ValueError(f"Unexpected frame size {im.size}")
                proc.stdin.write(im.convert("RGB").tobytes())
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, args)
    return path


def select_sample_indices(n_frames, k=8, seed=None, jitter=False):
    if n_frames < 1 or k < 1:
        raise ValueError("Empty sample")
    k = min(n_frames, k)
    positions = np.linspace(0, n_frames-1, k)
    if jitter and k > 2:
        borders = np.floor((positions[:-1]+positions[1:])/2).astype(int)
        positions[1:-1] = np.random.default_rng(seed).integers(borders[:-1]+1, borders[1:]+1)
    return positions.round().astype(int).tolist()


def _labeled(frame, label, index, fps):
    h, w = frame.shape[:2]
    canvas = Image.new("RGB", (w, h+36), "#101828")
    canvas.paste(Image.fromarray(frame), (0, 36))
    text = f"{label} | FRAME {index} | {index/fps:.4f} s | {w}x{h}"
    font = ImageFont.load_default(size=20)
    banner = Image.new("RGB", (int(font.getlength(text))+20, 36), "#101828")
    ImageDraw.Draw(banner).text((10, 6), text, fill="white", font=font)
    if banner.width > w:
        banner = banner.resize((w, 36))
    canvas.paste(banner)
    return canvas


def _png(frame, label, index, fps=24):
    buf = io.BytesIO()
    _labeled(frame, label, index, fps).save(buf, "PNG", compress_level=2)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def encode_labeled_frames(frames_u8, indices, label="CLIP", fps=24):
    return [_png(frames_u8[i], label, i, fps) for i in indices]


def encode_paired_frames(before_u8, after_u8, indices, before_label="BEFORE (Turn 1)",
                         after_label="AFTER (Turn 2)", fps=24):
    return [uri for i in indices for uri in
            (_png(before_u8[i], before_label, i, fps), _png(after_u8[i], after_label, i, fps))]


def extract_frames(path, indices=None):
    frames, _ = decode_video(path)
    return frames if indices is None else frames[list(indices)]


def render_contact_sheet(frames, indices=None, fps=24, label="CLIP", columns=2):
    indices = select_sample_indices(len(frames)) if indices is None else indices
    h, w = frames.shape[1:3]
    sheet = Image.new("RGB", (columns*w, ((len(indices)+columns-1)//columns)*(h+36)))
    for j, i in enumerate(indices):
        sheet.paste(_labeled(frames[i], label, i, fps), (j % columns*w, j//columns*(h+36)))
    return sheet

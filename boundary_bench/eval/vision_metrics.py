"""Blind CLIP and DINOv2 measurements on RGB pixels and public text."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from . import CACHE
from .preservation import _localized_mask
from .video_io import select_sample_indices

DEFAULT_CLIP_MODEL = os.getenv("BOUNDARY_CLIP_MODEL", "openai/clip-vit-base-patch32")
DEFAULT_DINO_MODEL = os.getenv("BOUNDARY_DINO_MODEL", "facebook/dinov2-base")


class CLIPDINOEncoder:
    def __init__(self, clip_model=None, dino_model=None, device=None, batch_size=16):
        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, CLIPModel

        self._torch = torch
        self.clip_model = str(clip_model or DEFAULT_CLIP_MODEL)
        self.dino_model = str(dino_model or DEFAULT_DINO_MODEL)
        self.device = device or os.getenv("BOUNDARY_VISION_DEVICE") or (
            "cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self._clip_images = AutoImageProcessor.from_pretrained(self.clip_model)
        self._tokenizer = AutoTokenizer.from_pretrained(self.clip_model)
        self._clip = CLIPModel.from_pretrained(self.clip_model).to(self.device).eval()
        self._dino_images = AutoImageProcessor.from_pretrained(self.dino_model)
        self._dino = AutoModel.from_pretrained(self.dino_model).to(self.device).eval()

    def _normalized(self, output):
        # Transformers versions return either projected tensors or pooled outputs.
        tensor = getattr(output, "pooler_output", output)
        return self._torch.nn.functional.normalize(tensor.float(), dim=-1).cpu().numpy()

    def _batches(self, frames, processor, **options):
        for start in range(0, len(frames), self.batch_size):
            # Processors may wrap NumPy memory in writable PyTorch tensors.
            batch = [x if x.flags.writeable else x.copy() for x in frames[start:start+self.batch_size]]
            inputs = processor(images=batch, return_tensors="pt", **options)
            yield inputs["pixel_values"].to(self.device)

    def encode_clip_images(self, frames_u8) -> np.ndarray:
        with self._torch.inference_mode():
            return np.concatenate([self._normalized(self._clip.get_image_features(pixel_values=x))
                                   for x in self._batches(frames_u8, self._clip_images)])

    def encode_clip_text(self, text: str) -> np.ndarray:
        words = text.split()
        chunks = [" ".join(words[:45])]
        for start in range(30, len(words)-15, 30):
            chunks.append(" ".join(words[start:start+45]))
        # Token overflow also covers dense punctuation and text without word spaces.
        limit = self._clip.config.text_config.max_position_embeddings
        tokens = self._tokenizer(chunks, padding=True, truncation=True, max_length=limit,
                                 return_overflowing_tokens=True, stride=limit//4, return_tensors="pt")
        with self._torch.inference_mode():
            inputs = {k: tokens[k].to(self.device) for k in ("input_ids", "attention_mask")}
            vectors = self._normalized(self._clip.get_text_features(**inputs))
        vector = vectors.mean(axis=0)
        return vector / max(np.linalg.norm(vector), 1e-12)

    def encode_dino_frames(self, frames_u8, return_patches=False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        config = self._dino.config
        size = config.image_size
        cls, patches = [], []
        # Resize the entire canvas so patch coordinates align with protected pixels.
        with self._torch.inference_mode():
            for x in self._batches(frames_u8, self._dino_images, do_center_crop=False,
                                   size={"height": size, "width": size}):
                hidden = self._dino(pixel_values=x).last_hidden_state
                cls.append(self._normalized(hidden[:, 0]))
                if return_patches:
                    spatial = hidden[:, 1+getattr(config, "num_register_tokens", 0):]
                    batch, count, dim = spatial.shape
                    side = math.isqrt(count)
                    if not side or side*side != count:
                        raise ValueError("Expected a square DINO patch grid")
                    patches.append(self._normalized(spatial.reshape(batch, side, side, dim)))
        embeddings = np.concatenate(cls)
        return (embeddings, np.concatenate(patches)) if return_patches else embeddings


def _digest(array):
    if array is None:
        return None
    array = np.asarray(array)
    h = sha256(str((array.shape, array.dtype)).encode())
    h.update(np.ascontiguousarray(array))
    return h.hexdigest()


def _cos(a, b):
    return np.clip(np.sum(a*b, axis=-1), 0., 1.)


def _consistency(vectors):
    if len(vectors) < 2:
        return 1., 1., 1.
    adjacent = _cos(vectors[1:], vectors[:-1])
    anchor = _cos(vectors[1:], vectors[0])
    return float((.5*(adjacent+anchor)).mean()), float(adjacent.mean()), float(adjacent.min())


def _preservation(before, after, indices, mask, encoder, patches):
    _, previous = encoder.encode_dino_frames(before[indices], return_patches=True)
    similarities = _cos(previous, patches)
    masks = None if mask is None else np.broadcast_to(np.asarray(mask, bool), after.shape[:-1])
    scores = []
    for i, grid in zip(indices, similarities):
        edited = (masks[i] if masks is not None else
                  _localized_mask(np.max(np.abs(before[i].astype(np.int16)-after[i]), axis=2)))
        protected = Image.fromarray((~edited).astype(np.float32))
        keep = np.asarray(protected.resize(grid.shape[::-1], Image.Resampling.BOX)) >= .5
        scores.append(float(grid[keep].mean() if keep.any() else grid.mean()))
    return float(np.mean(scores)), min(scores)


def eval_vision_metrics(frames_u8, fps, instruction, encoder, *, prev_frames=None, turn1_frames=None,
                        edit_mask=None, union_mask=None, ref_images=None, video_sha256=None,
                        prev_sha256=None, turn1_sha256=None, cache_dir=CACHE/"vision_v1"):
    n = len(frames_u8)
    k = min(n, max(16, min(32, round(n / max(fps, 1e-6) * 4))))
    indices = select_sample_indices(n, k)
    refs = ref_images or []
    path = None
    if cache_dir is not None and video_sha256:
        assets = [(r["asset_id"], r["sha256"]) for r in refs]
        fallback = f"{type(encoder).__module__}.{type(encoder).__qualname__}"
        key = (getattr(encoder, "clip_model", fallback), getattr(encoder, "dino_model", fallback), video_sha256,
               prev_sha256 or _digest(prev_frames), turn1_sha256 or _digest(turn1_frames),
               sha256(instruction.encode()).hexdigest(), _digest(edit_mask), _digest(union_mask),
               assets, indices)
        path = Path(cache_dir)/(sha256(json.dumps(key).encode()).hexdigest()+".json")
        if path.exists():
            return json.loads(path.read_text("utf8"))

    # Encode the union once. Only the dense sample contributes to temporal scores.
    revision = prev_frames is not None and prev_frames.shape == frames_u8.shape
    p_idx = select_sample_indices(n, min(n, 16)) if revision else []
    sample = sorted(set(indices).union(p_idx))
    frames = frames_u8[sample]
    clip = encoder.encode_clip_images(frames)
    text = encoder.encode_clip_text(instruction)
    if revision:
        dino, patches = encoder.encode_dino_frames(frames, return_patches=True)
    else:
        dino = encoder.encode_dino_frames(frames)
    dense = np.searchsorted(sample, indices)
    c, d = clip[dense], dino[dense]
    subject, da, dm = _consistency(d)
    frame, ca, cm = _consistency(c)
    cosine = float((c @ text).mean())
    pres = minimum = initial = shift = None
    if revision:
        positions = np.searchsorted(sample, p_idx)
        current = patches[positions]
        pres, minimum = _preservation(prev_frames, frames_u8, p_idx, edit_mask, encoder, current)
        before = encoder.encode_clip_images(prev_frames[p_idx])
        shift = float((clip[positions] @ text).mean() - (before @ text).mean())
        if turn1_frames is not None and turn1_frames.shape == frames_u8.shape:
            initial, _ = _preservation(turn1_frames, frames_u8, p_idx, union_mask, encoder, current)

    fidelity = {}
    for ref in refs:
        key = ref["asset_id"]
        asset = encoder.encode_dino_frames(ref["image_u8"][None])[0]
        matches = _cos(d, asset)
        fidelity[key] = float(matches[0] if "start" in key.lower() else
                              matches[-1] if "end" in key.lower() else matches.max())
    result = dict(sample_indices=indices, dino_subject_consistency=subject,
                  dino_adjacent_consistency=da, dino_min_adjacent=dm, dino_drift_end=float(_cos(d[-1], d[0])),
                  clip_frame_consistency=frame, clip_adjacent_consistency=ca, clip_min_adjacent=cm,
                  clip_text_cosine=cosine, clip_text_score=float(np.clip(2.5*max(cosine, 0.), 0., 1.)),
                  temporal_vision_score=.70*(.5*(da+ca)) + .30*(.5*(subject+frame)),
                  vision_abrupt_subject_drop=dm < .65 and cm < .75,
                  dino_preservation_similarity=pres, dino_preservation_min=minimum,
                  dino_initial_preservation_similarity=initial, clip_edit_shift=shift,
                  dino_asset_fidelity=float(np.mean(list(fidelity.values()))) if fidelity else None,
                  asset_fidelity_by_id=fidelity)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(result, allow_nan=False)
        with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
            tmp.write(payload)
        Path(tmp.name).replace(path)
    return result

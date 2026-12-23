"""Local OCR only. Do not let optional engines fetch model weights."""
from functools import lru_cache

from .video_io import select_sample_indices


@lru_cache(None)
def _engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
        ocr = RapidOCR()
        return lambda frame: ocr(frame[:, :, ::-1])[0] or []
    except (ImportError, OSError, RuntimeError):
        pass
    try:
        from easyocr import Reader
        return Reader(["en"], gpu=False, download_enabled=False).readtext
    except (ImportError, OSError, RuntimeError):
        return None


def select_ocr_indices(n_frames, fps=24, min_frames=16, max_frames=24):
    if n_frames <= 0:
        return []
    k = min(n_frames, max(min_frames, min(max_frames, round(n_frames / max(fps, 1e-6) * 3))))
    return select_sample_indices(n_frames, k=k)


def eval_ocr(frames_u8, indices=None, fps=24):
    frames = select_ocr_indices(len(frames_u8), fps) if indices is None else list(indices)
    engine = _engine()
    if engine is None:
        return dict(status="unsupported", passed=None, sample_indices=frames,
                    evidence="No local OCR engine installed; deferring to high-res VLM transcription")
    rows = [{"frame": i, "text": text, "confidence": float(conf)}
            for i in frames for _, text, conf in engine(frames_u8[i])]
    return dict(status="observed" if rows else "unobservable", passed=None, sample_indices=frames,
                evidence="Local transcription for review", transcriptions=rows)


def _substring_cer(target, text):
    # Free text prefix and suffix, but every target character must be aligned.
    if target in text:
        return 0.
    prev = [0] * (len(text)+1)
    for i, a in enumerate(target, 1):
        row = [i]
        for j, b in enumerate(text, 1):
            row.append(min(row[-1]+1, prev[j]+1, prev[j-1]+(a != b)))
        prev = row
    return min(prev)/max(len(target), 1)


def eval_text_targets(frames, spec, tolerance=None, indices=None, fps=24, low_conf_threshold=.85):
    if "spec" in spec:
        tolerance, spec = spec.get("tolerance"), spec["spec"]
    try:
        data = eval_ocr(frames, [0] if spec.get("at_start") else indices, fps=fps)
    except (RuntimeError, ValueError, OSError, ImportError):
        return dict(status="unsupported", passed=None, evidence="OCR unavailable locally")
    if data["status"] == "unsupported":
        return data
    cer_max = (tolerance or {}).get("cer_max", 0.)
    if data["status"] != "observed":
        return dict(data, cer={s: 1. for s in spec["strings"]}, cer_max=cer_max,
                    targets={s: dict(cer=1., text="", confidence=0., low_confidence=True, passed=False)
                             for s in spec["strings"]})
    targets = {}
    for s in spec["strings"]:
        error, neg_conf, text = min((_substring_cer(s, r["text"]), -r["confidence"], r["text"])
                                    for r in data["transcriptions"])
        targets[s] = dict(cer=error, text=text, confidence=-neg_conf,
                          low_confidence=-neg_conf < low_conf_threshold, passed=error <= cer_max)
    errors = {s: t["cer"] for s, t in targets.items()}
    ok = bool(errors) and max(errors.values()) <= cer_max
    return dict(status="passed" if ok else "failed", passed=ok, cer=errors, targets=targets,
                low_confidence_targets=[s for s, t in targets.items() if t["low_confidence"]],
                sample_indices=data.get("sample_indices", []), cer_max=cer_max, evidence=f"CER {errors}")


def cross_verify_ocr_with_vlm(row, spec, tolerance=None, vlm=None, low_conf_threshold=.85,
                              contradiction_cer_max=.45):
    entries = (vlm or {}).get("observed_transcriptions")
    texts = [t for t in entries if isinstance(t, str) and t.strip()] if isinstance(entries, list) else []
    if row.get("status") not in ("failed", "unobservable") or not texts:
        return row
    limit = (tolerance or {}).get("cer_max", row.get("cer_max", 0.))
    local = row.get("cer", {})
    errors = {s: local.get(s, 1.) for s in spec["strings"]}
    observed, rescued = {}, []
    for s, error in errors.items():
        target = row.get("targets", {}).get(s, {})
        if target.get("passed", error <= limit):
            continue
        # Legacy failed rows without confidence cannot establish a low-confidence miss.
        if (row["status"] != "unobservable" and target.get("confidence", 1.) >= low_conf_threshold
                and target.get("cer", error) <= contradiction_cer_max):
            continue
        observed[s] = min(_substring_cer(s, t) for t in texts)
        if observed[s] <= limit:
            errors[s] = observed[s]
            rescued.append(s)
    result = dict(row, passed=False, local_cer=dict(local), cer=errors, vlm_cer=observed,
                  cross_verified_targets=rescued)
    if rescued:
        ok = max(errors.values()) <= limit
        result.update(status="passed" if ok else "failed", passed=ok,
                      evidence=f"VLM cross-verification of {rescued}, final CER {errors}")
    return result

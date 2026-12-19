"""Local OCR only. Do not let optional engines fetch model weights."""
from functools import lru_cache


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


def eval_ocr(frames_u8, indices=None):
    engine = _engine()
    if engine is None:
        return dict(status="unsupported", passed=None,
                    evidence="No local OCR engine installed; deferring to high-res VLM transcription")
    frames = range(len(frames_u8)) if indices is None else indices
    rows = [{"frame": i, "text": text, "confidence": float(conf)}
            for i in frames for _, text, conf in engine(frames_u8[i])]
    return dict(status="observed" if rows else "unobservable", passed=None,
                evidence="Local transcription for review", transcriptions=rows)


def _cer(target, text):
    prev = list(range(len(text)+1))
    for i, a in enumerate(target, 1):
        row = [i]
        for j, b in enumerate(text, 1):
            row.append(min(row[-1]+1, prev[j]+1, prev[j-1]+(a != b)))
        prev = row
    return prev[-1]/max(len(target), 1)


def eval_text_targets(frames, spec, tolerance=None, indices=None):
    if "spec" in spec:
        tolerance, spec = spec.get("tolerance"), spec["spec"]
    try:
        data = eval_ocr(frames, [0] if spec.get("at_start") else indices)
    except (RuntimeError, ValueError, OSError, ImportError):
        return dict(status="unsupported", passed=None, evidence="OCR unavailable locally")
    if data["status"] != "observed":
        return data
    errors = {s: min(0. if s in row["text"] else _cer(s, row["text"])
                     for row in data["transcriptions"]) for s in spec["strings"]}
    ok = bool(errors) and max(errors.values()) <= (tolerance or {}).get("cer_max", 0.)
    return dict(status="passed" if ok else "failed", passed=ok, cer=errors, evidence=f"CER {errors}")

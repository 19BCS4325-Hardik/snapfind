"""Image/text embedding model (open_clip), on Apple MPS when available, else CPU.

Default: Google's SigLIP 2 (ViT-B/16, 256 px), which also reads text in screenshots well and gives a
calibrated match probability. Choose another with SNAPFIND_MODEL="<architecture>:<pretrained tag>",
e.g. "ViT-B-32:laion2b_s34b_b79k" (older, ~3x faster, less accurate).
Weights download once from Hugging Face (~1.5 GB) and are cached in ~/.cache/huggingface.
"""
import logging
import os
import threading
from functools import lru_cache

import numpy as np

log = logging.getLogger("snapfind.clip")

DEFAULT_MODEL = "ViT-B-16-SigLIP2-256:webli"
MODEL_NAME, PRETRAINED = os.environ.get("SNAPFIND_MODEL", DEFAULT_MODEL).split(":", 1)

_lock = threading.Lock()
_state = {"model": None, "preprocess": None, "tokenizer": None, "device": None, "error": None, "side": 224,
          "calibration": None, "dtype": None}


def model_id() -> str:
    return f"{MODEL_NAME}:{PRETRAINED}"


def _load():
    if _state["model"] is not None or _state["error"]:
        return
    with _lock:
        if _state["model"] is not None or _state["error"]:
            return
        try:
            import open_clip
            import torch

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            log.info("Loading visual model %s (%s) on %s ...", MODEL_NAME, PRETRAINED, device)
            model, preprocess = _create(open_clip)
            # Half precision on the Mac GPU: ~1.4x faster, same results in our tests.
            dtype = torch.float16 if device == "mps" else torch.float32
            model.eval().to(device, dtype=dtype)
            _state["dtype"] = dtype
            size = getattr(model.visual, "image_size", 224)
            _state["side"] = int(size[0] if isinstance(size, (tuple, list)) else size)
            bias = getattr(model, "logit_bias", None)
            if bias is not None:  # SigLIP models: similarities map to a calibrated match probability
                _state["calibration"] = (float(model.logit_scale.detach().float().exp()), float(bias.detach().float()))
            _state.update(
                model=model,
                preprocess=preprocess,
                device=device,
            )
            log.info("Visual model ready on %s", device)
        except Exception as e:
            log.exception("Could not load CLIP; visual search disabled")
            _state["error"] = str(e)


def _create(open_clip):
    """Load from the local Hugging Face cache without touching the network; download only if missing."""
    import huggingface_hub.constants as hf

    was = hf.HF_HUB_OFFLINE
    try:
        hf.HF_HUB_OFFLINE = True
        model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
        tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    except Exception:
        log.info("Model not downloaded yet; fetching it from Hugging Face (one time)...")
        hf.HF_HUB_OFFLINE = was
        model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
        tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    finally:
        hf.HF_HUB_OFFLINE = was
    _state["tokenizer"] = tokenizer
    return model, preprocess


def download() -> None:
    """Fetch the model once (used by run.sh before the first start), then exit."""
    import open_clip

    _create(open_clip)


def available() -> bool:
    _load()
    return _state["model"] is not None


def status() -> dict:
    return {"loaded": _state["model"] is not None, "device": _state["device"], "error": _state["error"],
            "model": model_id()}


def match_probability(sims):
    """For SigLIP models, turn cosine similarities into the probability (0..1) that the image
    matches the text. Returns None for CLIP models, which have no calibrated scale."""
    cal = _state["calibration"]
    if cal is None:
        return None
    scale, bias = cal
    return 1.0 / (1.0 + np.exp(-(scale * np.asarray(sims) + bias)))


def image_side() -> int:
    """Input resolution of the model (shorter side the image is resized to)."""
    return _state["side"]


def embed_images(images) -> np.ndarray | None:
    """Embed a list of RGB PIL images. Returns float32 [N, D], L2-normalised, or None if CLIP is unavailable."""
    if not images or not available():
        return None
    import torch

    with _lock, torch.no_grad():
        batch = torch.stack([_state["preprocess"](im) for im in images]).to(_state["device"], _state["dtype"])
        feats = _state["model"].encode_image(batch).float()
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)


@lru_cache(maxsize=256)
def _embed_text_cached(text: str) -> bytes | None:
    if not available():
        return None
    import torch

    with _lock, torch.no_grad():
        tokens = _state["tokenizer"]([text]).to(_state["device"])
        feats = _state["model"].encode_text(tokens).float()
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)[0].tobytes()


def embed_text(text: str) -> np.ndarray | None:
    b = _embed_text_cached(text.strip().lower())
    return np.frombuffer(b, dtype=np.float32) if b else None

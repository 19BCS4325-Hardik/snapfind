"""CLIP (open_clip ViT-B-32) image and text embeddings, on Apple MPS when available, else CPU."""
import logging
import threading
from functools import lru_cache

import numpy as np

log = logging.getLogger("snapfind.clip")

MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"

_lock = threading.Lock()
_state = {"model": None, "preprocess": None, "tokenizer": None, "device": None, "error": None}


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
            log.info("Loading CLIP %s (%s) on %s ...", MODEL_NAME, PRETRAINED, device)
            model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
            model.eval().to(device)
            _state.update(
                model=model,
                preprocess=preprocess,
                tokenizer=open_clip.get_tokenizer(MODEL_NAME),
                device=device,
            )
            log.info("CLIP ready on %s", device)
        except Exception as e:
            log.exception("Could not load CLIP; visual search disabled")
            _state["error"] = str(e)


def available() -> bool:
    _load()
    return _state["model"] is not None


def status() -> dict:
    return {"loaded": _state["model"] is not None, "device": _state["device"], "error": _state["error"]}


def embed_images(images) -> np.ndarray | None:
    """Embed a list of RGB PIL images. Returns float32 [N, D], L2-normalised, or None if CLIP is unavailable."""
    if not images or not available():
        return None
    import torch

    with _lock, torch.no_grad():
        batch = torch.stack([_state["preprocess"](im) for im in images]).to(_state["device"])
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

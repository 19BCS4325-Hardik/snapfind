"""OCR: Apple Vision via ocrmac, with Tesseract as a fallback."""
import logging

from PIL import Image

log = logging.getLogger("snapfind.ocr")

_backend = None


def _detect_backend() -> str:
    global _backend
    if _backend:
        return _backend
    try:
        from ocrmac import ocrmac  # noqa: F401
        _backend = "vision"
    except Exception as e:  # not on macOS, or pyobjc missing
        log.warning("ocrmac unavailable (%s); falling back to Tesseract", e)
        try:
            import pytesseract
            pytesseract.get_tesseract_version()
            _backend = "tesseract"
        except Exception as e2:
            log.error("Tesseract unavailable too (%s); OCR disabled", e2)
            _backend = "none"
    return _backend


def backend() -> str:
    return _detect_backend()


def _order(results):
    """Sort Vision results top-to-bottom, left-to-right. bbox is (x, y, w, h), origin bottom-left."""
    return sorted(results, key=lambda r: (-round(r[2][1] + r[2][3], 2), r[2][0]))


def recognize(img: Image.Image) -> str:
    """Return the text found in an RGB PIL image ('' if none)."""
    b = _detect_backend()
    if b == "vision":
        try:
            from ocrmac import ocrmac
            res = ocrmac.OCR(img, recognition_level="accurate", language_preference=None).recognize()
            return "\n".join(t for t, conf, _ in _order(res) if conf >= 0.3).strip()
        except Exception as e:
            log.warning("Vision OCR failed (%s); trying Tesseract", e)
    if b in ("vision", "tesseract"):
        try:
            import pytesseract
            return pytesseract.image_to_string(img).strip()
        except Exception as e:
            log.warning("Tesseract OCR failed: %s", e)
    return ""

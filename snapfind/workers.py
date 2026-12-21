"""Image work that runs in worker processes: decoding, resizing and OCR.

Kept free of torch so worker processes start fast. Every function takes a path and returns
plain picklable data; errors come back as {"error": ...} instead of raising.
"""
import os
from datetime import datetime

from PIL import Image, ImageOps

from . import config

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:  # HEIC support is optional
    pass

def init_worker():
    """Runs once in each worker process. macOS image libraries print harmless warnings about
    some files' metadata straight to stderr; silence them here (errors are returned, not printed)."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)


OCR_MAX_SIDE = 1600  # Vision finds the same text at this size, ~3x faster than full resolution


def _exif_date(img: Image.Image):
    try:
        exif = img.getexif()
        raw = exif.get_ifd(0x8769).get(36867) or exif.get(306)  # DateTimeOriginal, then DateTime
        if raw:
            return datetime.strptime(str(raw).strip("\x00"), "%Y:%m:%d %H:%M:%S").timestamp()
    except Exception:
        pass
    return None


def _to_rgb(img: Image.Image) -> Image.Image:
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        return bg
    return img.convert("RGB")


def _mac_decode(path: str, max_side: int):
    """Decode a shrunk copy with macOS's own image decoder (fast for HEIC). None if unavailable."""
    try:
        import Quartz
        from Foundation import NSURL
    except Exception:
        return None
    src = Quartz.CGImageSourceCreateWithURL(NSURL.fileURLWithPath_(path), None)
    if src is None:
        return None
    opts = {
        Quartz.kCGImageSourceCreateThumbnailFromImageAlways: True,   # never use a tiny embedded preview
        Quartz.kCGImageSourceThumbnailMaxPixelSize: max_side,
        Quartz.kCGImageSourceCreateThumbnailWithTransform: True,     # apply EXIF rotation
        Quartz.kCGImageSourceShouldCacheImmediately: True,
    }
    cg = Quartz.CGImageSourceCreateThumbnailAtIndex(src, 0, opts)
    if cg is None:
        return None
    w, h = Quartz.CGImageGetWidth(cg), Quartz.CGImageGetHeight(cg)
    ctx = Quartz.CGBitmapContextCreate(None, w, h, 8, w * 4, Quartz.CGColorSpaceCreateDeviceRGB(),
                                       Quartz.kCGImageAlphaNoneSkipLast)
    Quartz.CGContextDrawImage(ctx, Quartz.CGRectMake(0, 0, w, h), cg)
    stride = Quartz.CGBitmapContextGetBytesPerRow(ctx)
    buf = bytes(Quartz.CGBitmapContextGetData(ctx).as_buffer(stride * h))
    return Image.frombuffer("RGBA", (w, h), buf, "raw", "RGBA", stride, 1).convert("RGB")


def _heif_size(path: str):
    try:
        import pillow_heif

        f = pillow_heif.open_heif(path)
        img = f[f.primary_index]
        return img.size, _exif_date(Image.open(path))
    except Exception:
        return None, None


def open_image(path: str, max_side: int | None = None):
    """Open an image as RGB, upright, shrunk so its longer side is at most max_side.

    JPEGs are decoded at reduced scale directly (much faster than decoding then shrinking).
    Returns (image, full_width, full_height, exif_date).
    """
    if max_side and path.lower().endswith((".heic", ".heif")):
        # Full HEIC decoding is slow (~260 ms for an iPhone photo); macOS decodes a small copy ~3x faster.
        try:
            small = _mac_decode(path, max_side)
        except Exception:
            small = None
        if small is not None:
            (full_w, full_h), taken = _heif_size(path)
            if full_w is None:
                full_w, full_h = small.size
            return small, full_w, full_h, taken
    img = Image.open(path)
    full_w, full_h = img.size
    taken = _exif_date(img)
    if max_side and max(full_w, full_h) > max_side and img.format == "JPEG":
        img.draft("RGB", (max_side, max_side))
    img.seek(0)  # first frame of GIFs
    img = ImageOps.exif_transpose(img)
    img = _to_rgb(img)
    if max_side and max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.BILINEAR)
    return img, full_w, full_h, taken


def prepare_visual(path: str, side: int) -> dict:
    """Small copy for the CLIP model (shorter side = side), plus size and EXIF date."""
    try:
        if os.path.getsize(path) > config.MAX_FILE_BYTES:
            return {"error": "too big"}
        img, w, h, taken = open_image(path, max_side=None if side is None else side * 4)
        if min(w, h) < config.MIN_SIDE_PX:
            return {"error": "too small"}
        scale = side / min(img.size)
        if scale < 1:
            img = img.resize((max(side, round(img.width * scale)), max(side, round(img.height * scale))),
                             Image.BICUBIC)
        img = img.convert("RGB")  # a plain in-memory copy (decoder objects can't cross processes)
        return {"pixels": img.tobytes(), "size": img.size, "width": w, "height": h, "taken": taken}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def prepare_text(path: str) -> dict:
    """OCR text of the image (shrunk to OCR_MAX_SIDE first)."""
    from . import ocr

    try:
        img, _, _, _ = open_image(path, max_side=OCR_MAX_SIDE)
        return {"text": ocr.recognize(img)}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}

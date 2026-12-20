"""Indexer: scans folders and processes images (OCR + CLIP) on one background worker thread."""
import logging
import os
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

from . import clip_model, config, db, ocr

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:  # HEIC support is optional
    pass

log = logging.getLogger("snapfind.indexer")

BATCH = 8
SETTLE_SECONDS = 1.0  # wait for files that were just written to finish


def file_state(path: str):
    st = os.stat(path)
    return st.st_mtime, st.st_size, getattr(st, "st_birthtime", st.st_mtime)


def _exif_date(img: Image.Image):
    try:
        exif = img.getexif()
        raw = exif.get_ifd(0x8769).get(36867) or exif.get(306)  # DateTimeOriginal, then DateTime
        if raw:
            return datetime.strptime(str(raw).strip("\x00"), "%Y:%m:%d %H:%M:%S").timestamp()
    except Exception:
        pass
    return None


def load_image(path: str) -> Image.Image:
    img = Image.open(path)
    img.seek(0)  # first frame of GIFs
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[-1])
            img = bg
        else:
            img = img.convert("RGB")
    return img


def iter_images(folder: str):
    root = Path(folder)
    if not root.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(root, onerror=lambda e: None):
        dirnames[:] = [d for d in dirnames if not config.skip_dir(d)]
        for name in filenames:
            if config.is_image(name):
                yield os.path.join(dirpath, name)


class Indexer:
    def __init__(self):
        self.q: queue.Queue[tuple[str, bool]] = queue.Queue()  # (path, force)
        self.pending: set[str] = set()
        self._pending_lock = threading.Lock()
        self.stats = {"indexed": 0, "skipped": 0, "errors": 0, "scanning": False, "current": None,
                      "last_scan": None}
        self._stop = threading.Event()
        self._scan_lock = threading.Lock()  # one folder scan at a time
        self._thread = threading.Thread(target=self._run, name="snapfind-indexer", daemon=True)

    # ---- public API -------------------------------------------------------------
    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()

    def enqueue(self, path: str, force: bool = False):
        path = os.path.abspath(path)
        with self._pending_lock:
            if path in self.pending:
                return
            self.pending.add(path)
        self.q.put((path, force))

    def queue_size(self) -> int:
        return len(self.pending)

    def scan(self, folders=None, force: bool = False) -> dict:
        """Walk folders, enqueue new/changed images, and drop index entries for files that are gone."""
        with self._scan_lock:
            return self._scan(folders, force)

    def _scan(self, folders, force) -> dict:
        folders = [config.normalize_folder(f) for f in (folders or config.folders())]
        self.stats["scanning"] = True
        try:
            known = db.all_paths()
            seen, queued = set(), 0
            for folder in folders:
                for path in iter_images(folder):
                    seen.add(path)
                    try:
                        mtime, size, _ = file_state(path)
                    except OSError:
                        continue
                    if force or known.get(path) != (mtime, size):
                        self.enqueue(path, force)
                        queued += 1
            # Remove entries whose file was deleted, or that are no longer under any watched folder.
            # Check against *all* configured folders: a scan of one new folder must not drop the others.
            watched = [config.normalize_folder(f) for f in config.folders()]
            gone = [p for p in known if p not in seen and (not os.path.exists(p) or not _under(p, watched))]
            removed = db.delete_paths(gone)
            self.stats["last_scan"] = time.time()
            log.info("Scan done: %d queued, %d removed, %d known", queued, removed, len(known))
            return {"queued": queued, "removed": removed}
        finally:
            self.stats["scanning"] = False

    def scan_async(self, folders=None, force=False):
        threading.Thread(target=self.scan, args=(folders, force), daemon=True).start()

    def index_now(self, path: str) -> bool:
        """Synchronously index one file (used by tests and the worker)."""
        return self._process([(os.path.abspath(path), False)]) > 0

    # ---- worker ---------------------------------------------------------------
    def _run(self):
        while not self._stop.is_set():
            try:
                first = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            batch = [first]
            while len(batch) < BATCH:
                try:
                    batch.append(self.q.get_nowait())
                except queue.Empty:
                    break
            try:
                self._process(batch)
            except Exception:
                log.exception("Batch failed")
            finally:
                with self._pending_lock:
                    self.pending.difference_update(p for p, _ in batch)

    def _process(self, batch) -> int:
        items = []  # (path, mtime, size, taken, img, text)
        for path, force in batch:
            self.stats["current"] = path
            try:
                if not os.path.isfile(path):
                    db.delete_paths([path])
                    continue
                mtime, size, birth = file_state(path)
                if time.time() - mtime < SETTLE_SECONDS:  # file may still be being written
                    time.sleep(SETTLE_SECONDS)
                    mtime, size, birth = file_state(path)
                if not force and db.get_state(path) == (mtime, size):
                    self.stats["skipped"] += 1
                    continue
                if size > config.MAX_FILE_BYTES or size == 0:
                    self.stats["skipped"] += 1
                    continue
                with Image.open(path) as raw:
                    taken = _exif_date(raw) or birth
                img = load_image(path)
                if min(img.size) < config.MIN_SIDE_PX:
                    self.stats["skipped"] += 1
                    continue
                text = ocr.recognize(img)
                items.append((path, mtime, size, taken, img, text))
            except Exception as e:
                self.stats["errors"] += 1
                log.warning("Could not read %s: %s", path, e)

        if not items:
            self.stats["current"] = None
            return 0
        vecs = clip_model.embed_images([it[4] for it in items])
        now = time.time()
        for i, (path, mtime, size, taken, img, text) in enumerate(items):
            vec = vecs[i] if vecs is not None else None
            db.upsert(path, mtime, size, taken, img.width, img.height, text, vec, Path(path).name, now)
            self.stats["indexed"] += 1
            log.info("Indexed %s (%d chars of text)", path, len(text))
        self.stats["current"] = None
        return len(items)


def _under(path: str, folders) -> bool:
    return any(path == f or path.startswith(f.rstrip(os.sep) + os.sep) for f in folders)

"""Indexer: registers files from the watched folders, then fills in the index in two passes.

1. Visual pass (fast): worker processes decode a small copy of each image, the GPU embeds them
   in batches. After this pass every image can be found by what it shows.
2. Text pass: worker processes run OCR (on a copy shrunk to 1600 px), newest images first.

What is left to do lives in the database (clip IS NULL / ocr_done = 0), so indexing resumes
after a restart, and removing a folder simply deletes its rows.
"""
import logging
import multiprocessing
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from PIL import Image

from . import clip_model, config, db, workers

log = logging.getLogger("snapfind.indexer")

VISUAL_BATCH = 64
TEXT_BATCH = 32
EMBED_BATCH = 32
DEFAULT_WORKERS = max(2, min(8, os.cpu_count() or 2))  # decoding scales with cores; OCR levels off at ~4


def file_state(path: str):
    st = os.stat(path)
    return st.st_mtime, st.st_size, getattr(st, "st_birthtime", st.st_mtime)


def load_image(path: str, max_side: int | None = None):
    """RGB, upright copy of an image (used for thumbnails and tests)."""
    return workers.open_image(path, max_side)[0]


def iter_images(folder: str, recursive: bool = True):
    """Yield image paths in folder; only its top level unless recursive."""
    if not os.path.isdir(folder):
        return
    if not recursive:
        try:
            with os.scandir(folder) as it:
                for e in it:
                    if config.is_image(e.name) and e.is_file():
                        yield e.path
        except OSError:
            return
        return
    folder_skipped = config.skip_path(folder)
    for dirpath, dirnames, filenames in os.walk(folder, onerror=lambda e: None):
        dirnames[:] = [d for d in dirnames if not config.skip_dir(d)
                       and (folder_skipped or not config.skip_path(os.path.join(dirpath, d)))]
        for name in filenames:
            if config.is_image(name):
                yield os.path.join(dirpath, name)


def count_images(folder: str, recursive: bool = True, limit: int = 200_000) -> dict:
    """Count images a folder would add (stops at limit so huge trees answer quickly)."""
    n = 0
    for _ in iter_images(config.normalize_folder(folder), recursive):
        n += 1
        if n >= limit:
            return {"count": n, "capped": True}
    return {"count": n, "capped": False}


class Indexer:
    def __init__(self, num_workers: int = DEFAULT_WORKERS):
        self.num_workers = num_workers
        self.stats = {"errors": 0, "scanning": False, "phase": None, "last_scan": None, "rate": None}
        self._pool = None
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._scan_lock = threading.Lock()
        self._batch_lock = threading.Lock()  # one batch at a time (worker thread or tests)
        self._model_checked = False
        self._thread = None

    # ---- lifecycle ----------------------------------------------------------------
    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="snapfind-indexer", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=10)
        if self._pool:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None

    # ---- registering files ------------------------------------------------------------
    def enqueue(self, path: str, force: bool = False):
        """Register one new or changed file (from the watcher) and wake the worker."""
        path = os.path.abspath(path)
        if not config.is_watched(path):
            return
        try:
            mtime, size, birth = file_state(path)
        except OSError:
            return
        if db.register([(path, mtime, size, birth)], time.time(), force):
            self._wake.set()

    def queue_size(self) -> int:
        p = db.progress()
        return max(p["visual_todo"], p["text_todo"])

    def purge_unwatched(self) -> int:
        """Delete index rows (done or not) that the folder settings no longer cover."""
        entries = config.folder_entries()
        gone = [p for p in db.all_paths() if not config.is_watched(p, entries)]
        n = db.delete_paths(gone)
        if n:
            log.info("Removed %d images outside the watched folders", n)
        return n

    def scan(self, entries=None, force: bool = False) -> dict:
        """Walk folders, register new/changed images, and drop rows that should no longer be there.

        entries: list of {"path", "recursive"} to walk; default is every configured folder.
        """
        with self._scan_lock:
            return self._scan(entries, force)

    def _scan(self, entries, force) -> dict:
        entries = entries if entries is not None else config.folder_entries()
        self.stats["scanning"] = True
        try:
            known = db.all_paths()
            seen, batch, queued = set(), [], 0
            now = time.time()
            for entry in entries:
                for path in iter_images(config.normalize_folder(entry["path"]), entry.get("recursive", True)):
                    seen.add(path)
                    try:
                        mtime, size, birth = file_state(path)
                    except OSError:
                        continue
                    if force or known.get(path) != (mtime, size):
                        batch.append((path, mtime, size, birth))
                    if len(batch) >= 1000:
                        queued += db.register(batch, now, force)
                        batch = []
                        self._wake.set()
            queued += db.register(batch, now, force)
            # Drop rows whose file was deleted or that the folder settings no longer cover.
            # Check against *all* configured folders: a scan of one new folder must not drop the others.
            all_entries = config.folder_entries()
            gone = [p for p in known if p not in seen
                    and (not os.path.exists(p) or not config.is_watched(p, all_entries))]
            removed = db.delete_paths(gone)
            self.stats["last_scan"] = time.time()
            log.info("Scan done: %d new or changed, %d removed, %d known before", queued, removed, len(known))
            self._wake.set()
            return {"queued": queued, "removed": removed}
        finally:
            self.stats["scanning"] = False

    def scan_async(self, entries=None, force=False):
        threading.Thread(target=self.scan, args=(entries, force), daemon=True).start()

    # ---- processing -------------------------------------------------------------------
    def _run(self):
        while not self._stop.is_set():
            try:
                done = self.run_once()
            except Exception:
                log.exception("Indexing batch failed")
                done = 0
                time.sleep(2)
            if not done:
                self.stats["phase"] = None
                self._wake.wait(timeout=5)
                self._wake.clear()

    def run_once(self) -> int:
        """Process one batch: the visual pass first, then OCR. Returns how many images were handled."""
        with self._batch_lock:
            if clip_model.available():
                self._check_model()
                rows = db.todo_visual(VISUAL_BATCH)
                if rows:
                    return self._visual_batch(rows)
            rows = db.todo_text(TEXT_BATCH)
            if rows:
                return self._text_batch(rows)
            return 0

    def run_until_idle(self) -> int:
        total = 0
        while n := self.run_once():
            total += n
        return total

    def _check_model(self):
        """If the embedding model changed since the vectors were made, recompute them all."""
        if self._model_checked:
            return
        current, stored = clip_model.model_id(), db.get_meta("model")
        if stored != current:
            if stored is not None:
                n = db.reset_vectors()
                log.info("Model changed from %s to %s: re-embedding %d images", stored, current, n)
            db.set_meta("model", current)
        self._model_checked = True

    def _visual_batch(self, rows) -> int:
        self.stats["phase"] = "visual"
        t = time.time()
        side = clip_model.image_side()
        results = self._map(workers.prepare_visual, [r["path"] for r in rows], side)
        ok, failed = [], []
        for row, res in zip(rows, results):
            if "error" in res:
                failed.append(row)
            else:
                ok.append((row, res))
        self._handle_failures(failed, results=[r for r in results if "error" in r])
        saved = []
        for k in range(0, len(ok), EMBED_BATCH):
            chunk = ok[k:k + EMBED_BATCH]
            vecs = clip_model.embed_images([Image.frombytes("RGB", res["size"], res["pixels"]) for _, res in chunk])
            if vecs is None:
                return 0  # model unavailable; the text pass still runs
            for (row, res), vec in zip(chunk, vecs):
                saved.append((row["id"], row["mtime"], vec, res["width"], res["height"], res["taken"]))
        n = db.save_visual(saved) if saved else 0
        self._rate(len(rows), t)
        log.info("Visual pass: %d images (%d failed) in %.1fs", n, len(failed), time.time() - t)
        return len(rows)

    def _text_batch(self, rows) -> int:
        self.stats["phase"] = "text"
        t = time.time()
        results = self._map(workers.prepare_text, [r["path"] for r in rows])
        saved, failed = [], []
        for row, res in zip(rows, results):
            if "error" in res and not os.path.exists(row["path"]):
                failed.append(row)
            else:  # unreadable for OCR but otherwise fine: keep it, just without text
                saved.append((row["id"], row["mtime"], res.get("text", ""), Path(row["path"]).name))
        self._handle_failures(failed)
        n = db.save_text(saved)
        self._rate(len(rows), t)
        log.info("Text pass: %d images in %.1fs", n, time.time() - t)
        return len(rows)

    def _handle_failures(self, rows, results=()):
        if not rows:
            return
        missing = [r["path"] for r in rows if not os.path.exists(r["path"])]
        db.delete_paths(missing)
        broken = [r["id"] for r in rows if os.path.exists(r["path"])]
        db.mark_failed(broken)
        self.stats["errors"] += len(broken)
        for r in list(results)[:3]:
            log.debug("Skipped: %s", r.get("error"))

    def _rate(self, n, started):
        dt = max(time.time() - started, 1e-6)
        self.stats["rate"] = round(n / dt, 1)

    # ---- worker processes ----------------------------------------------------------------
    def _get_pool(self):
        if self._pool is None:
            self._pool = ProcessPoolExecutor(self.num_workers, mp_context=multiprocessing.get_context("spawn"),
                                             initializer=workers.init_worker)
        return self._pool

    def _map(self, fn, paths, *args):
        """Run fn(path, *args) for each path in the worker processes; one bad file can't stop the batch."""
        if self.num_workers <= 0:
            return [fn(p, *args) for p in paths]
        try:
            futures = [self._get_pool().submit(fn, p, *args) for p in paths]
            return [self._result(f) for f in futures]
        except BrokenProcessPool:
            # A worker crashed (e.g. a corrupt file took down the decoder). Retry one at a time
            # so only the file that crashes again is marked as failed.
            log.warning("A worker process crashed; retrying this batch one file at a time")
            self._pool = None
            out = []
            for p in paths:
                try:
                    out.append(self._get_pool().submit(fn, p, *args).result())
                except BrokenProcessPool:
                    self._pool = None
                    out.append({"error": "crashed the decoder"})
                except Exception as e:
                    out.append({"error": f"{type(e).__name__}: {e}"})
            return out

    @staticmethod
    def _result(future):
        try:
            return future.result()
        except BrokenProcessPool:
            raise
        except Exception as e:  # e.g. a result that couldn't be sent back: skip that file only
            return {"error": f"{type(e).__name__}: {e}"}

"""SQLite storage: image rows, an FTS5 index over OCR text, and CLIP vectors as float32 BLOBs.

Indexing happens in two passes, tracked per row so it survives restarts:
  1. visual: clip IS NULL      -> decode a small copy, compute the CLIP vector
  2. text:   ocr_done = 0      -> run OCR, fill ocr_text and the FTS index
Rows with failed = 1 (unreadable or too small) are skipped and never shown.
"""
import sqlite3
import threading
from contextlib import contextmanager

import numpy as np

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id          INTEGER PRIMARY KEY,
    path        TEXT UNIQUE NOT NULL,
    mtime       REAL NOT NULL,
    size        INTEGER NOT NULL,
    taken       REAL NOT NULL,          -- best guess of when the image was made (unix time)
    width       INTEGER,
    height      INTEGER,
    ocr_text    TEXT NOT NULL DEFAULT '',
    clip        BLOB,                   -- float32 L2-normalised image embedding (NULL = not done yet)
    indexed_at  REAL NOT NULL,
    ocr_done    INTEGER NOT NULL DEFAULT 0,
    failed      INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS images_taken ON images(taken DESC);
CREATE VIRTUAL TABLE IF NOT EXISTS images_fts USING fts5(
    ocr_text, filename, tokenize = 'porter unicode61 remove_diacritics 2'
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""

_write_lock = threading.Lock()
_vec_cache = {"version": -1, "ids": None, "mat": None}
_version = 0  # bumped on every vector change so the in-memory matrix gets rebuilt


def connect() -> sqlite3.Connection:
    config.ensure_dirs()
    conn = sqlite3.connect(config.DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


@contextmanager
def session(write: bool = False):
    conn = connect()
    try:
        if write:
            with _write_lock:
                yield conn
                conn.commit()
        else:
            yield conn
    finally:
        conn.close()


def init() -> None:
    with session(write=True) as c:
        c.executescript(SCHEMA)
        cols = {r["name"] for r in c.execute("PRAGMA table_info(images)")}
        # Databases from version 0.1 had OCR done for every row.
        if "ocr_done" not in cols:
            c.execute("ALTER TABLE images ADD COLUMN ocr_done INTEGER NOT NULL DEFAULT 1")
        if "failed" not in cols:
            c.execute("ALTER TABLE images ADD COLUMN failed INTEGER NOT NULL DEFAULT 0")
        c.execute("CREATE INDEX IF NOT EXISTS images_todo_visual ON images(failed, taken DESC) WHERE clip IS NULL")
        c.execute("CREATE INDEX IF NOT EXISTS images_todo_text ON images(failed, taken DESC) WHERE ocr_done = 0")
    _bump()


def _bump():
    global _version
    _version += 1


# ---- meta -------------------------------------------------------------------------
def get_meta(key: str):
    with session() as c:
        row = c.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None


def set_meta(key: str, value: str):
    with session(write=True) as c:
        c.execute("INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                  (key, value))


def reset_vectors() -> int:
    """Forget every CLIP vector (after switching models); the indexer recomputes them."""
    with session(write=True) as c:
        n = c.execute("UPDATE images SET clip = NULL WHERE clip IS NOT NULL").rowcount
    _bump()
    return n


# ---- registering files (cheap: no image decoding) ----------------------------------------
def all_paths() -> dict[str, tuple[float, int]]:
    with session() as c:
        return {r["path"]: (r["mtime"], r["size"]) for r in c.execute("SELECT path, mtime, size FROM images")}


def get_state(path: str):
    """Return (mtime, size) for a known path, or None."""
    with session() as c:
        row = c.execute("SELECT mtime, size FROM images WHERE path=?", (path,)).fetchone()
        return (row["mtime"], row["size"]) if row else None


def register(items, now: float, force: bool = False) -> int:
    """Add or reset rows for new/changed files. items: iterable of (path, mtime, size, birthtime).

    A changed file (different mtime/size) or force=True puts the row back into both to-do passes.
    """
    n = 0
    with session(write=True) as c:
        for path, mtime, size, birth in items:
            row = c.execute("SELECT id, mtime, size FROM images WHERE path=?", (path,)).fetchone()
            if row and not force and (row["mtime"], row["size"]) == (mtime, size):
                continue
            if row:
                c.execute("UPDATE images SET mtime=?, size=?, taken=?, clip=NULL, ocr_done=0, failed=0, "
                          "indexed_at=? WHERE id=?", (mtime, size, birth, now, row["id"]))
            else:
                c.execute("INSERT INTO images (path, mtime, size, taken, indexed_at) VALUES (?,?,?,?,?)",
                          (path, mtime, size, birth, now))
            n += 1
    if n:
        _bump()
    return n


def delete_paths(paths) -> int:
    paths = list(paths)
    if not paths:
        return 0
    n = 0
    with session(write=True) as c:
        for p in paths:
            row = c.execute("SELECT id FROM images WHERE path=?", (p,)).fetchone()
            if row:
                c.execute("DELETE FROM images_fts WHERE rowid=?", (row["id"],))
                c.execute("DELETE FROM images WHERE id=?", (row["id"],))
                (config.THUMB_DIR / f"{row['id']}.jpg").unlink(missing_ok=True)
                n += 1
    if n:
        _bump()
    return n


# ---- the two passes ------------------------------------------------------------------
def todo_visual(limit: int):
    with session() as c:
        return c.execute("SELECT id, path, mtime FROM images WHERE clip IS NULL AND failed = 0 "
                         "ORDER BY taken DESC LIMIT ?", (limit,)).fetchall()


def todo_text(limit: int):
    with session() as c:
        return c.execute("SELECT id, path, mtime FROM images WHERE ocr_done = 0 AND failed = 0 "
                         "ORDER BY taken DESC LIMIT ?", (limit,)).fetchall()


def save_visual(rows) -> int:
    """rows: (id, mtime, vec | None, width, height, taken). Skips rows whose file changed meanwhile."""
    n = 0
    with session(write=True) as c:
        for img_id, mtime, vec, width, height, taken in rows:
            blob = vec.astype(np.float32).tobytes() if vec is not None else None
            n += c.execute("UPDATE images SET clip=?, width=?, height=?, taken=COALESCE(?, taken) WHERE id=? AND mtime=?",
                           (blob, width, height, taken, img_id, mtime)).rowcount
    if n:
        _bump()
    return n


def save_text(rows) -> int:
    """rows: (id, mtime, text, filename). Skips rows whose file changed or was removed meanwhile."""
    n = 0
    with session(write=True) as c:
        for img_id, mtime, text, filename in rows:
            if c.execute("UPDATE images SET ocr_text=?, ocr_done=1 WHERE id=? AND mtime=?",
                         (text, img_id, mtime)).rowcount:
                c.execute("DELETE FROM images_fts WHERE rowid=?", (img_id,))
                c.execute("INSERT INTO images_fts (rowid, ocr_text, filename) VALUES (?,?,?)", (img_id, text, filename))
                n += 1
    return n


def mark_failed(ids) -> None:
    ids = list(ids)
    if not ids:
        return
    with session(write=True) as c:
        c.executemany("UPDATE images SET failed=1 WHERE id=?", [(i,) for i in ids])
    _bump()


def progress() -> dict:
    with session() as c:
        r = c.execute(
            "SELECT COUNT(*) AS total, "
            "SUM(failed = 0 AND clip IS NULL) AS visual_todo, "
            "SUM(failed = 0 AND ocr_done = 0) AS text_todo, "
            "SUM(failed) AS failed FROM images"
        ).fetchone()
    total, failed = r["total"] or 0, r["failed"] or 0
    return {"total": total - failed, "visual_todo": r["visual_todo"] or 0,
            "text_todo": r["text_todo"] or 0, "failed": failed}


# ---- reading for search ---------------------------------------------------------------
def get(img_id: int):
    with session() as c:
        return c.execute(
            "SELECT id, path, taken, width, height, ocr_text FROM images WHERE id=? AND failed=0", (img_id,)
        ).fetchone()


def count() -> int:
    with session() as c:
        return c.execute("SELECT COUNT(*) FROM images WHERE failed=0").fetchone()[0]


def recent(limit: int = 60):
    with session() as c:
        return c.execute(
            "SELECT id, path, taken, width, height, ocr_text FROM images WHERE failed=0 "
            "ORDER BY taken DESC LIMIT ?", (limit,)
        ).fetchall()


def vectors():
    """Return (ids ndarray, matrix ndarray[N, D]) for every image with a CLIP vector. Cached in memory."""
    if _vec_cache["version"] == _version and _vec_cache["ids"] is not None:
        return _vec_cache["ids"], _vec_cache["mat"]
    version = _version
    with session() as c:
        rows = c.execute("SELECT id, clip FROM images WHERE clip IS NOT NULL AND failed=0").fetchall()
    if rows:
        ids = np.array([r["id"] for r in rows], dtype=np.int64)
        mat = np.vstack([np.frombuffer(r["clip"], dtype=np.float32) for r in rows])
    else:
        ids, mat = np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float32)
    _vec_cache.update(version=version, ids=ids, mat=mat)
    return ids, mat

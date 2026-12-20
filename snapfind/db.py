"""SQLite storage: image rows, an FTS5 index over OCR text, and CLIP vectors as float32 BLOBs."""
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
    clip        BLOB,                   -- float32 L2-normalised CLIP image embedding
    indexed_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS images_taken ON images(taken DESC);
CREATE VIRTUAL TABLE IF NOT EXISTS images_fts USING fts5(
    ocr_text, filename, tokenize = 'porter unicode61 remove_diacritics 2'
);
"""

_write_lock = threading.Lock()
_vec_cache = {"version": -1, "ids": None, "mat": None}
_version = 0  # bumped on every write so the in-memory vector matrix gets rebuilt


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


def _bump():
    global _version
    _version += 1


def get_state(path: str):
    """Return (mtime, size) for an indexed path, or None."""
    with session() as c:
        row = c.execute("SELECT mtime, size FROM images WHERE path=?", (path,)).fetchone()
        return (row["mtime"], row["size"]) if row else None


def all_paths() -> dict[str, tuple[float, int]]:
    with session() as c:
        return {r["path"]: (r["mtime"], r["size"]) for r in c.execute("SELECT path, mtime, size FROM images")}


def upsert(path, mtime, size, taken, width, height, ocr_text, vec, filename, indexed_at):
    blob = vec.astype(np.float32).tobytes() if vec is not None else None
    with session(write=True) as c:
        row = c.execute("SELECT id FROM images WHERE path=?", (path,)).fetchone()
        if row:
            img_id = row["id"]
            c.execute(
                "UPDATE images SET mtime=?, size=?, taken=?, width=?, height=?, ocr_text=?, clip=?, indexed_at=? "
                "WHERE id=?",
                (mtime, size, taken, width, height, ocr_text, blob, indexed_at, img_id),
            )
            c.execute("DELETE FROM images_fts WHERE rowid=?", (img_id,))
        else:
            cur = c.execute(
                "INSERT INTO images (path, mtime, size, taken, width, height, ocr_text, clip, indexed_at) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (path, mtime, size, taken, width, height, ocr_text, blob, indexed_at),
            )
            img_id = cur.lastrowid
        c.execute("INSERT INTO images_fts (rowid, ocr_text, filename) VALUES (?,?,?)", (img_id, ocr_text, filename))
        _bump()
        return img_id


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
                thumb = config.THUMB_DIR / f"{row['id']}.jpg"
                thumb.unlink(missing_ok=True)
                n += 1
        _bump()
    return n


def get(img_id: int):
    with session() as c:
        return c.execute(
            "SELECT id, path, taken, width, height, ocr_text FROM images WHERE id=?", (img_id,)
        ).fetchone()


def count() -> int:
    with session() as c:
        return c.execute("SELECT COUNT(*) FROM images").fetchone()[0]


def recent(limit: int = 60):
    with session() as c:
        return c.execute(
            "SELECT id, path, taken, width, height, ocr_text FROM images ORDER BY taken DESC LIMIT ?", (limit,)
        ).fetchall()


def vectors():
    """Return (ids ndarray, matrix ndarray[N, D]) for every image with a CLIP vector. Cached in memory."""
    if _vec_cache["version"] == _version and _vec_cache["ids"] is not None:
        return _vec_cache["ids"], _vec_cache["mat"]
    version = _version
    with session() as c:
        rows = c.execute("SELECT id, clip FROM images WHERE clip IS NOT NULL").fetchall()
    if rows:
        ids = np.array([r["id"] for r in rows], dtype=np.int64)
        mat = np.vstack([np.frombuffer(r["clip"], dtype=np.float32) for r in rows])
    else:
        ids, mat = np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float32)
    _vec_cache.update(version=version, ids=ids, mat=mat)
    return ids, mat

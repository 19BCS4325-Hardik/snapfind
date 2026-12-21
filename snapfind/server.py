"""FastAPI app: search API, thumbnails, open/reveal, and folder settings."""
import logging
import os
import subprocess
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from . import clip_model, config, db, ocr
from .indexer import Indexer, count_images, load_image
from .search import search as run_search
from .watcher import Watcher

log = logging.getLogger("snapfind.server")
STATIC = Path(__file__).parent / "static"
THUMB_SIZE = 400

indexer = Indexer()
watcher = Watcher(indexer)


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init()
    indexer.start()
    if os.environ.get("SNAPFIND_NO_BACKGROUND") != "1":
        threading.Thread(target=clip_model.available, daemon=True).start()  # warm up the model
        if config.load()["setup_done"]:  # otherwise wait until the user picks folders on /setup
            watcher.start()
            indexer.scan_async()
    yield
    watcher.stop()
    indexer.stop()


app = FastAPI(title="SnapFind", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def same_origin_only(request: Request, call_next):
    """Block other websites from calling this local server (cross-origin writes, DNS rebinding)."""
    host = request.headers.get("host", "")
    if host.rsplit(":", 1)[0] not in ("localhost", "127.0.0.1", "testserver"):
        return JSONResponse({"detail": "bad host"}, status_code=403)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if origin and origin != f"http://{host}":
            return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
    return await call_next(request)


# ---- pages -----------------------------------------------------------------------
@app.get("/")
def index_page():
    return FileResponse(STATIC / "index.html")


@app.get("/settings")
def settings_page():
    return FileResponse(STATIC / "settings.html")


@app.get("/setup")
def setup_page():
    return FileResponse(STATIC / "setup.html")


# ---- search & images -------------------------------------------------------------
@app.get("/api/search")
def api_search(q: str = "", limit: int = 60):
    limit = max(1, min(limit, 300))
    return {"query": q, "results": run_search(q, limit)}


def _row_or_404(img_id: int):
    row = db.get(img_id)
    if not row:
        raise HTTPException(404, "not found")
    return row


@app.get("/api/thumb/{img_id}")
def api_thumb(img_id: int):
    row = _row_or_404(img_id)
    src = row["path"]
    if not os.path.exists(src):
        raise HTTPException(404, "file is gone")
    thumb = config.THUMB_DIR / f"{img_id}.jpg"
    if not thumb.exists() or thumb.stat().st_mtime < os.stat(src).st_mtime:
        img = load_image(src, max_side=THUMB_SIZE * 2)
        img.thumbnail((THUMB_SIZE, THUMB_SIZE), Image.LANCZOS)
        img.save(thumb, "JPEG", quality=82)
    return FileResponse(thumb, media_type="image/jpeg", headers={"Cache-Control": "max-age=300"})


class OpenRequest(BaseModel):
    action: str = "open"  # "open" (Preview) or "reveal" (Finder)


@app.post("/api/open/{img_id}")
def api_open(img_id: int, body: OpenRequest):
    row = _row_or_404(img_id)
    path = row["path"]
    if not os.path.exists(path):
        raise HTTPException(404, "file is gone")
    if body.action == "reveal":
        cmd = ["open", "-R", path]
    elif body.action == "open":
        cmd = ["open", "-a", "Preview", path]
    else:
        raise HTTPException(400, "action must be 'open' or 'reveal'")
    subprocess.run(cmd, check=False)
    return {"ok": True}


# ---- status & settings -----------------------------------------------------------
@app.get("/api/status")
def api_status():
    cfg = config.load()
    p = db.progress()
    return {
        "setup_done": cfg["setup_done"],
        "indexed": p["total"],              # images known (searchable once the visual pass reaches them)
        "visual_todo": p["visual_todo"],    # still waiting for the visual pass
        "text_todo": p["text_todo"],        # still waiting for OCR
        "queue": max(p["visual_todo"], p["text_todo"]),
        "scanning": indexer.stats["scanning"],
        "phase": indexer.stats["phase"],
        "rate": indexer.stats["rate"],      # images per second in the last batch
        "errors": p["failed"],
        "ocr": ocr.backend(),
        "clip": clip_model.status(),
        "folders": cfg["folders"],
    }


class FolderRequest(BaseModel):
    path: str
    recursive: bool = True


class SetupRequest(BaseModel):
    folders: list[FolderRequest]


def _folder_list():
    return {"folders": [dict(f, exists=os.path.isdir(f["path"])) for f in config.folder_entries()]}


def _apply(cfg, scan_entries=None):
    """Save settings, then make the watcher, queue and index match them."""
    config.save(cfg)
    watcher.restart()
    indexer.purge_unwatched()
    indexer.scan_async(scan_entries)  # scan_entries=None: full scan, which also drops unwatched entries


def _find(cfg, path):
    norm = config.normalize_folder(path)
    for f in cfg["folders"]:
        if f["path"] in (path, norm):
            return f
    return None


@app.get("/api/suggestions")
def api_suggestions():
    """Folders offered on the setup page."""
    return {
        "screenshots": config.screenshot_dir(),
        "home": config.HOME,
        "common": [p for p in (os.path.join(config.HOME, d) for d in ("Desktop", "Downloads", "Pictures", "Documents"))
                   if os.path.isdir(p)],
    }


@app.get("/api/estimate")
def api_estimate(path: str, recursive: bool = True):
    norm = config.normalize_folder(path)
    if not os.path.isdir(norm):
        raise HTTPException(400, f"Not a folder: {norm}")
    return dict(count_images(norm, recursive), path=norm)


@app.post("/api/pick-folder")
def api_pick_folder():
    """Open the macOS folder picker and return the chosen folder (null if cancelled)."""
    script = 'POSIX path of (choose folder with prompt "Choose a folder for SnapFind to search")'
    try:
        out = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return {"path": None}
    path = out.stdout.strip()
    return {"path": config.normalize_folder(path) if out.returncode == 0 and path else None}


@app.post("/api/setup")
def api_setup(body: SetupRequest):
    entries = []
    for f in body.folders:
        norm = config.normalize_folder(f.path)
        if not os.path.isdir(norm):
            raise HTTPException(400, f"Not a folder: {norm}")
        if norm not in [e["path"] for e in entries]:
            entries.append({"path": norm, "recursive": f.recursive})
    if not entries:
        raise HTTPException(400, "Pick at least one folder")
    _apply({"folders": entries, "setup_done": True})
    return _folder_list()


@app.get("/api/folders")
def api_folders():
    return _folder_list()


@app.post("/api/folders")
def api_add_folder(body: FolderRequest):
    path = config.normalize_folder(body.path)
    if not os.path.isdir(path):
        raise HTTPException(400, f"Not a folder: {path}")
    cfg = config.load()
    existing = _find(cfg, path)
    if existing:
        existing["recursive"] = body.recursive
    else:
        cfg["folders"].append({"path": path, "recursive": body.recursive})
    cfg["setup_done"] = True
    _apply(cfg)
    return _folder_list()


@app.patch("/api/folders")
def api_update_folder(body: FolderRequest):
    """Change a folder's "include subfolders" setting."""
    cfg = config.load()
    f = _find(cfg, body.path)
    if not f:
        raise HTTPException(404, "folder not in list")
    f["recursive"] = body.recursive
    _apply(cfg)
    return _folder_list()


@app.delete("/api/folders")
def api_remove_folder(body: FolderRequest):
    cfg = config.load()
    f = _find(cfg, body.path)
    if not f:
        raise HTTPException(404, "folder not in list")
    cfg["folders"].remove(f)
    _apply(cfg)  # the full scan drops entries that are no longer under a watched folder
    return _folder_list()


@app.post("/api/reindex")
def api_reindex(force: bool = False):
    indexer.scan_async(force=force)
    return {"ok": True, "force": force}

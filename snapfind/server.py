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
from .indexer import Indexer, load_image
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
        img = load_image(src)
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
    return {
        "indexed": db.count(),
        "queue": indexer.queue_size(),
        "scanning": indexer.stats["scanning"],
        "current": indexer.stats["current"],
        "errors": indexer.stats["errors"],
        "ocr": ocr.backend(),
        "clip": clip_model.status(),
        "folders": config.folders(),
    }


class FolderRequest(BaseModel):
    path: str


@app.get("/api/folders")
def api_folders():
    return {"folders": [{"path": f, "exists": os.path.isdir(f)} for f in config.folders()]}


@app.post("/api/folders")
def api_add_folder(body: FolderRequest):
    path = config.normalize_folder(body.path)
    if not os.path.isdir(path):
        raise HTTPException(400, f"Not a folder: {path}")
    cfg = config.load()
    if path not in cfg["folders"]:
        cfg["folders"].append(path)
        config.save(cfg)
        watcher.restart()
        indexer.scan_async([path])
    return api_folders()


@app.delete("/api/folders")
def api_remove_folder(body: FolderRequest):
    cfg = config.load()
    target = body.path if body.path in cfg["folders"] else config.normalize_folder(body.path)
    if target not in cfg["folders"]:
        raise HTTPException(404, "folder not in list")
    cfg["folders"].remove(target)
    config.save(cfg)
    watcher.restart()
    indexer.scan_async()  # drops entries that are no longer under a watched folder
    return api_folders()


@app.post("/api/reindex")
def api_reindex(force: bool = False):
    indexer.scan_async(force=force)
    return {"ok": True, "force": force}

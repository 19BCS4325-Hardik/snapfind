"""App settings: data directory, the watched folders, and the rules for which files get indexed."""
import json
import os
import subprocess
import threading
from pathlib import Path

# All app data (database, thumbnails, settings) lives here. Override with SNAPFIND_HOME.
DATA_DIR = Path(os.environ.get("SNAPFIND_HOME", Path.home() / ".snapfind")).expanduser()
DB_PATH = DATA_DIR / "snapfind.db"
THUMB_DIR = DATA_DIR / "thumbs"
CONFIG_PATH = DATA_DIR / "config.json"

HOME = str(Path.home())

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".heic", ".heif", ".webp", ".gif", ".bmp", ".tif", ".tiff"}

# Directory names (or suffixes) that are never scanned.
SKIP_DIR_NAMES = {"node_modules", "__pycache__", ".git", ".venv", "venv", "site-packages"}
SKIP_DIR_SUFFIXES = (".app", ".photoslibrary", ".photolibrary", ".bundle", ".framework")
# Whole paths that are never scanned (system/app data inside the home folder).
SKIP_PATHS = {os.path.join(HOME, "Library"), os.path.join(HOME, "Applications")}

MAX_FILE_BYTES = 80 * 1024 * 1024  # skip anything bigger than 80 MB
MIN_SIDE_PX = 48  # skip tiny icons

_lock = threading.Lock()
_cache: dict | None = None  # parsed config, refreshed on save


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    THUMB_DIR.mkdir(parents=True, exist_ok=True)


def normalize_folder(path: str) -> str:
    return str(Path(path).expanduser().resolve())


def _entry(f) -> dict:
    """Folders used to be plain strings; now they are {"path", "recursive"}."""
    if isinstance(f, str):
        return {"path": normalize_folder(f), "recursive": True}
    return {"path": normalize_folder(f["path"]), "recursive": bool(f.get("recursive", True))}


def load() -> dict:
    global _cache
    with _lock:
        if _cache is not None:
            return json.loads(json.dumps(_cache))  # copy, so callers can't mutate the cache
        cfg = {"folders": [], "setup_done": False}
        if CONFIG_PATH.exists():
            try:
                raw = json.loads(CONFIG_PATH.read_text())
                cfg["folders"] = [_entry(f) for f in raw.get("folders", [])]
                cfg["setup_done"] = bool(raw.get("setup_done", False))
            except (OSError, json.JSONDecodeError, KeyError, TypeError):
                pass
        _cache = cfg
        return json.loads(json.dumps(cfg))


def save(cfg: dict) -> None:
    global _cache
    ensure_dirs()
    cfg = {"folders": [_entry(f) for f in cfg.get("folders", [])], "setup_done": bool(cfg.get("setup_done", True))}
    with _lock:
        tmp = CONFIG_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg, indent=2))
        tmp.replace(CONFIG_PATH)
        _cache = cfg


def folder_entries() -> list[dict]:
    return load()["folders"]


def folders() -> list[str]:
    return [f["path"] for f in folder_entries()]


def screenshot_dir() -> str:
    """Where macOS saves screenshots (Desktop unless changed in the Screenshot app)."""
    try:
        out = subprocess.run(["defaults", "read", "com.apple.screencapture", "location"],
                             capture_output=True, text=True, timeout=3).stdout.strip()
        if out and os.path.isdir(os.path.expanduser(out)):
            return normalize_folder(out)
    except Exception:
        pass
    return normalize_folder("~/Desktop")


# ---- which files count -------------------------------------------------------------
def is_image(path: str | Path) -> bool:
    p = Path(path)
    return p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")


def skip_dir(name: str) -> bool:
    return name.startswith(".") or name in SKIP_DIR_NAMES or name.endswith(SKIP_DIR_SUFFIXES)


def skip_path(path: str) -> bool:
    return any(path == s or path.startswith(s + os.sep) for s in SKIP_PATHS)


def under(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def matches_entry(path: str, entry: dict) -> bool:
    folder = entry["path"]
    if not entry["recursive"]:
        return os.path.dirname(path) == folder
    if not under(path, folder):
        return False
    rel = os.path.relpath(path, folder).split(os.sep)[:-1]
    return not any(skip_dir(part) for part in rel) and not (skip_path(path) and not skip_path(folder))


def is_watched(path: str, entries: list[dict] | None = None) -> bool:
    """True if path is an image that the current folder settings say should be indexed."""
    if not is_image(path):
        return False
    return any(matches_entry(path, e) for e in (entries if entries is not None else folder_entries()))

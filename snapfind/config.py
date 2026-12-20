"""App settings: data directory and the list of watched folders."""
import json
import os
import threading
from pathlib import Path

# All app data (database, thumbnails, settings) lives here. Override with SNAPFIND_HOME.
DATA_DIR = Path(os.environ.get("SNAPFIND_HOME", Path.home() / ".snapfind")).expanduser()
DB_PATH = DATA_DIR / "snapfind.db"
THUMB_DIR = DATA_DIR / "thumbs"
CONFIG_PATH = DATA_DIR / "config.json"

DEFAULT_FOLDERS = [
    str(Path.home() / "Desktop"),
    str(Path.home() / "Downloads"),
    str(Path.home() / "Pictures" / "Screenshots"),
]

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".heic", ".heif", ".webp", ".gif", ".bmp", ".tif", ".tiff"}

# Directory names (or suffixes) that are never scanned.
SKIP_DIR_NAMES = {"node_modules", "__pycache__", ".git", ".venv", "venv"}
SKIP_DIR_SUFFIXES = (".app", ".photoslibrary", ".photolibrary", ".bundle", ".framework")

MAX_FILE_BYTES = 80 * 1024 * 1024  # skip anything bigger than 80 MB
MIN_SIDE_PX = 48  # skip tiny icons

_lock = threading.Lock()


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    THUMB_DIR.mkdir(parents=True, exist_ok=True)


def load() -> dict:
    ensure_dirs()
    with _lock:
        if CONFIG_PATH.exists():
            try:
                cfg = json.loads(CONFIG_PATH.read_text())
                cfg.setdefault("folders", list(DEFAULT_FOLDERS))
                return cfg
            except (OSError, json.JSONDecodeError):
                pass
        return {"folders": list(DEFAULT_FOLDERS)}


def save(cfg: dict) -> None:
    ensure_dirs()
    with _lock:
        tmp = CONFIG_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg, indent=2))
        tmp.replace(CONFIG_PATH)


def folders() -> list[str]:
    return load()["folders"]


def normalize_folder(path: str) -> str:
    return str(Path(path).expanduser().resolve())


def is_image(path: str | Path) -> bool:
    p = Path(path)
    return p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")


def skip_dir(name: str) -> bool:
    return name.startswith(".") or name in SKIP_DIR_NAMES or name.endswith(SKIP_DIR_SUFFIXES)


def in_skipped_dir(path: str | Path, root: str | Path) -> bool:
    """True if any directory between root and path should be skipped."""
    try:
        rel = Path(path).relative_to(root)
    except ValueError:
        return False
    return any(skip_dir(part) for part in rel.parts[:-1])

"""Watch folders with watchdog and send new or changed images to the indexer."""
import logging
import os

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from . import config, db

log = logging.getLogger("snapfind.watcher")


class _Handler(FileSystemEventHandler):
    def __init__(self, indexer, entry):
        self.indexer = indexer
        self.entry = entry

    def _want(self, path: str) -> bool:
        return config.is_image(path) and config.matches_entry(os.path.abspath(path), self.entry)

    def on_created(self, event):
        if not event.is_directory and self._want(event.src_path):
            self.indexer.enqueue(event.src_path)

    def on_modified(self, event):
        self.on_created(event)

    def on_moved(self, event):
        # macOS saves screenshots as a hidden ".Screenshot…" file, then renames it.
        if event.is_directory:
            return
        if config.is_image(event.src_path):
            db.delete_paths([os.path.abspath(event.src_path)])
        if self._want(event.dest_path):
            self.indexer.enqueue(event.dest_path)

    def on_deleted(self, event):
        if not event.is_directory and config.is_image(event.src_path):
            db.delete_paths([os.path.abspath(event.src_path)])


class Watcher:
    def __init__(self, indexer):
        self.indexer = indexer
        self.observer = None

    def start(self, entries=None):
        """entries: list of {"path", "recursive"}; plain path strings are treated as recursive."""
        self.stop()
        self.observer = Observer()
        for e in entries if entries is not None else config.folder_entries():
            if isinstance(e, str):
                e = {"path": config.normalize_folder(e), "recursive": True}
            if os.path.isdir(e["path"]):
                self.observer.schedule(_Handler(self.indexer, e), e["path"], recursive=e["recursive"])
                log.info("Watching %s%s", e["path"], "" if e["recursive"] else " (top level only)")
            else:
                log.warning("Folder not found, not watching: %s", e["path"])
        self.observer.daemon = True
        self.observer.start()

    def stop(self):
        if self.observer:
            self.observer.stop()
            self.observer.join(timeout=5)
            self.observer = None

    def restart(self, entries=None):
        self.start(entries)

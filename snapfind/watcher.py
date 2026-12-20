"""Watch folders with watchdog and send new or changed images to the indexer."""
import logging
import os

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from . import config, db

log = logging.getLogger("snapfind.watcher")


class _Handler(FileSystemEventHandler):
    def __init__(self, indexer, root):
        self.indexer = indexer
        self.root = root

    def _want(self, path: str) -> bool:
        return config.is_image(path) and not config.in_skipped_dir(path, self.root)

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

    def start(self, folders=None):
        self.stop()
        self.observer = Observer()
        for f in folders or config.folders():
            if os.path.isdir(f):
                self.observer.schedule(_Handler(self.indexer, f), f, recursive=True)
                log.info("Watching %s", f)
            else:
                log.warning("Folder not found, not watching: %s", f)
        self.observer.daemon = True
        self.observer.start()

    def stop(self):
        if self.observer:
            self.observer.stop()
            self.observer.join(timeout=5)
            self.observer = None

    def restart(self, folders=None):
        self.start(folders)

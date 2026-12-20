# SnapFind

Search your Mac's screenshots and photos by the **text in them** or by **what they show**.
Everything runs locally and for free: there are no API keys or cloud services, and nothing leaves your machine.

- **Text search** uses Apple Vision OCR (through `ocrmac`), with Tesseract as a fallback. The text is stored in SQLite FTS5.
- **Visual search** uses the open CLIP model (ViT-B-32, `laion2b_s34b_b79k`) on Apple Silicon's GPU (MPS) or the CPU. You can search with descriptions like "a dog on a beach" or "bar chart".
- **Hybrid ranking:** both scores are combined into one list. Images that match on both text and visuals rank highest.
- **Auto-indexing:** new screenshots are picked up within a few seconds while SnapFind is running.
- **You choose the scope:** screenshots only, specific folders (with or without their subfolders), or your whole Mac.

## Requirements

- macOS (Apple Silicon or Intel) and Python 3.11 or newer
- About 1.5 GB of disk space for PyTorch and the CLIP model. The model (about 600 MB) downloads once, the first time you run SnapFind. After that it works offline.
- Optional: Tesseract (`brew install tesseract`). It is only used if Apple Vision isn't available.

## Setup

```bash
cd screenshot-search
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
source .venv/bin/activate
python -m snapfind
```

or run `./run.sh`. Both open http://localhost:8000 in your browser.

Options: `--port 8001` uses a different port, and `--no-browser` stops it from opening a browser tab.

### First run: choose what to search

The first time you open SnapFind, it asks what to index and shows how many images each choice would add and roughly how long that would take:

| Choice | What gets indexed |
|---|---|
| **Screenshots only** | The folder your Mac saves screenshots to (Desktop unless you changed it), top level only |
| **Choose folders** | Only the folders you pick. Use **Choose folder…** for the Finder picker, or type a path. Each folder has an **include subfolders** switch. |
| **Whole Mac** | Every image in your home folder, skipping `~/Library`, hidden folders, apps and the Photos library |

Nothing is indexed until you click **Start indexing**. Indexing then runs in the background, and the status line at the top shows how far it has got.
Roughly, it handles 2–10 images per second on Apple Silicon, so 1,000 images takes a few minutes.

Tip: Downloads often holds code projects and datasets with thousands of images. Add it with **include subfolders** turned off to index only the files saved directly in it.

> **macOS permissions:** the first time SnapFind reads Desktop or Downloads, macOS may ask whether
> Terminal (or your IDE) can access that folder. Click **Allow**. If you clicked "Don't Allow" earlier, turn the
> access on again under System Settings → Privacy & Security → Files and Folders (or Full Disk Access).

## Using it

- Type in the search box. Results update as you type, and the last word matches as a prefix.
- Each result has a badge showing why it matched: **text**, **visual** or **text + visual**. Matched words in the OCR text are highlighted.
- Click a thumbnail or **Open** to open the file in Preview. **Show in Finder** reveals the file in Finder.
- **Settings** (top right) lets you add or remove folders, and turn **include subfolders** on or off for each one. When you remove a folder or narrow its scope, its queued work is dropped right away and its images leave the index. Settings also has **Scan for changes**, which only processes new or changed files, **Re-index everything**, and **Run setup again**.
- With an empty search box, SnapFind shows the most recent images.

## Where data is stored

Everything lives in `~/.snapfind/`:

| File | What it holds |
|---|---|
| `snapfind.db` | SQLite database: paths, dates, OCR text (FTS5) and CLIP vectors (float32 BLOBs) |
| `thumbs/` | Cached thumbnails |
| `config.json` | Your folders and whether each one includes subfolders |

Set `SNAPFIND_HOME=/some/dir` to use a different location. To start over, delete `~/.snapfind`.
Your image files are never modified.

## What gets indexed

- File types: `png jpg jpeg heic heif webp gif bmp tif tiff`.
- Only the folders you chose are scanned, along with their subfolders if **include subfolders** is on. Hidden folders, `~/Library`, `.app` bundles, the Photos library package, `node_modules` and virtualenvs are always skipped.
- Files over 80 MB and images smaller than 48 px are skipped.
- A file is processed again only if its modified time or size changes. Deleted files drop out of the index automatically.

## Tests

```bash
pip install pytest httpx
python -m pytest -s tests
```

The tests build sample screenshots and copy a few photos that ship with macOS, giving them neutral names so the filename doesn't give away the answer.
They check OCR, the skip-unchanged logic, text and visual search, the API, the settings endpoints and the folder watcher.
`python tests/make_samples.py ~/Desktop/snapfind-samples` creates the same sample set if you want to try the UI on it.

## Project layout

```
snapfind/
  __main__.py     starts the server (python -m snapfind)
  config.py       data dir, folder list, file filters
  db.py           SQLite schema, FTS5, vector storage and in-memory vector matrix
  ocr.py          Apple Vision OCR, Tesseract fallback
  clip_model.py   open_clip image and text embeddings (MPS or CPU)
  indexer.py      folder scan plus a background worker (OCR and CLIP in batches)
  watcher.py      watchdog: index new or renamed screenshots
  search.py       hybrid ranking (bm25 and cosine similarity) and highlighted snippets
  server.py       FastAPI routes
  static/         index.html (search), setup.html (first run), settings.html, app.css
tests/
  make_samples.py, test_smoke.py
```

## Tuning the ranking

The ranking constants are at the top of `snapfind/search.py`:
- `TEXT_WEIGHT` and `CLIP_WEIGHT` set how much each kind of match counts.
- `CLIP_FLOOR` is the minimum similarity for a visual match. Raise it if you see too many loose matches.
- `CLIP_MARGIN` controls how far below the best visual match other results can be and still appear.

## Notes

- The server listens only on `127.0.0.1`. Requests from other websites, and requests with a non-localhost `Host` header, are refused.

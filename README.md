# SnapFind

**Find any screenshot or photo on your Mac by typing a word that's in it, or what it shows. Free, private, fully offline.**

![SnapFind searching for "certificate"](docs/screenshot.png)

## Quick start

```bash
git clone https://github.com/19BCS4325-Hardik/snapfind.git
cd snapfind
./run.sh
```

Your browser opens at http://localhost:8000. Pick which folders to index, then search. You need Python 3.11 or newer (see [Requirements](#requirements)).

## What it does:

Search your Mac's screenshots and photos by the **text in them** or by **what they show**.
Everything runs locally and for free: there are no API keys or cloud services, and nothing leaves your machine.

- **Text search** uses Apple Vision OCR (through `ocrmac`), with Tesseract as a fallback. The text is stored in SQLite FTS5.
- **Visual search** uses Google's open **SigLIP 2** model (ViT-B/16, 256 px, Apache 2.0) on Apple Silicon's GPU (MPS) or the CPU. You can search with descriptions like "sunset", "superman" or "a dog on a beach". It downloads once from Hugging Face; after that it runs offline.
- **Hybrid ranking:** both scores are combined into one list. Images that match on both text and visuals rank highest.
- **Auto-indexing:** new screenshots are picked up within a few seconds while SnapFind is running.
- **You choose the scope:** screenshots only, specific folders (with or without their subfolders), or your whole Mac.

## Requirements

- macOS on Apple Silicon or Intel.
- **Python 3.11 or newer.** The `python3` that comes with macOS is 3.9, which is too old. Check with `python3 --version`. If you get 3.9, install Python 3.12 from https://www.python.org/downloads/macos/ or run `brew install python@3.12`.
- About 3 GB of disk space for PyTorch and the visual model. The model (about 1.5 GB) downloads once from Hugging Face, the first time you run `./run.sh`. After that SnapFind works fully offline.
- Optional: Tesseract (`brew install tesseract`). It is only used if Apple Vision isn't available.

## Setup

The easiest way is to let `run.sh` do everything:

```bash
git clone https://github.com/19BCS4325-Hardik/snapfind.git
cd snapfind
./run.sh
```

On the first run it finds a suitable Python (3.11+), creates `.venv`, installs the requirements, downloads the visual model (about 1.5 GB, one time), and then starts SnapFind. If it can't find a suitable Python, it tells you what to install.

To set it up by hand instead:

```bash
python3.12 -m venv .venv          # use 3.11+, not the built-in python3
source .venv/bin/activate
pip install -r requirements.txt
python -m snapfind --download-model   # one-time model download (~1.5 GB), so the first start isn't slow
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

Nothing is indexed until you click **Start indexing**. Indexing then runs in the background in two passes, and the status line at the top shows how far each one has got:

1. **Visual pass** (about 18 images/s on Apple Silicon). Every image becomes searchable by what it shows.
2. **Text pass** (about 9 images/s). OCR reads the text in each image, newest images first.

For example, 10,000 images are searchable by content after about 10 minutes, and fully searchable by text after about 20.
If you quit SnapFind partway through, indexing continues where it stopped the next time you start it.

To change your choice later, click **Change folders** at the top right of the search page.

Tip: Downloads often holds code projects and datasets with thousands of images. Add it with **include subfolders** turned off to index only the files saved directly in it.

> **macOS permissions:** the first time SnapFind reads Desktop or Downloads, macOS may ask whether
> Terminal (or your IDE) can access that folder. Click **Allow**. If you clicked "Don't Allow" earlier, turn the
> access on again under System Settings → Privacy & Security → Files and Folders (or Full Disk Access).

## Using it

- Type in the search box. Results update as you type, and the last word matches as a prefix.
- Each result has a badge showing why it matched: **text**, **visual** or **text + visual**. Matched words in the OCR text are highlighted.
- Click a thumbnail or **Open** to open the file in Preview. **Show in Finder** reveals the file in Finder.
- **Settings** (top right) lets you add or remove folders, and turn **include subfolders** on or off for each one. When you remove a folder or narrow its scope, its queued work is dropped right away and its images leave the index. Settings also has **Scan for changes**, which only processes new or changed files, and **Re-index everything**.
- With an empty search box, SnapFind shows the most recent images.

## Search tips

- **Looking for words in an image?** Type a word you remember from it, such as a name, a company or an error message. Images containing all of your words rank above images that contain only some of them.
- **Looking for what an image shows?** Describe it in plain English: `sunset`, `a cat on a sofa`, `whiteboard with diagrams`. Short, concrete descriptions work better than long sentences.
- **Unusual names are fine.** OCR often reads `1` as `l` or `0` as `O`, so a search for `micro1` also finds images where OCR read `microl`.
- **Too many results?** Add another word. `receipt` finds every receipt; `receipt cafe` puts the café one first.
- **Can't find a new screenshot?** Check the status line under the search box. A new image becomes searchable by what it shows first, and its text shortly after.

## Where data is stored

Everything lives in `~/.snapfind/`:

| File | What it holds |
|---|---|
| `snapfind.db` | SQLite database: paths, dates, OCR text (FTS5) and visual-model vectors (float32 BLOBs) |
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
  clip_model.py   open_clip image and text embeddings (MPS or CPU); model set by SNAPFIND_MODEL
  indexer.py      folder scan, plus the two passes (visual, then text) driven from the database
  workers.py      decoding, resizing and OCR, run in parallel worker processes
  watcher.py      watchdog: index new or renamed screenshots
  search.py       hybrid ranking (bm25 and cosine similarity) and highlighted snippets
  server.py       FastAPI routes
  static/         index.html (search), setup.html (first run), settings.html, app.css
tests/
  make_samples.py, test_smoke.py
```

## The visual model

SnapFind uses **SigLIP 2** (`ViT-B-16-SigLIP2-256`, from Google, via [open_clip](https://github.com/mlfoundations/open_clip)).
In our tests it put the right image first for 43 of 43 descriptive searches, against 40 of 43 for the older CLIP ViT-B-32,
and it also understands screenshots ("python error traceback", "wifi password"). It's about twice as slow to index as CLIP.

The model weights are never stored in this repository. They download from Hugging Face into `~/.cache/huggingface`
the first time you run `./run.sh` (or `python -m snapfind --download-model`), and later starts load them without going online.

To use a different [open_clip](https://github.com/mlfoundations/open_clip) model, set `SNAPFIND_MODEL` to `<architecture>:<pretrained tag>`.
For example, the older CLIP is about 2× faster to index but less accurate:

```bash
SNAPFIND_MODEL="ViT-B-32:laion2b_s34b_b79k" ./run.sh
```

When the model changes, every image's visual data is recomputed automatically.

## How results are ranked

Every image gets two scores from 0 to 1:
- a **text score**: 0.6–0.9 if all the words you typed appear in its OCR text, lower if only some do;
- a **visual score**: from SigLIP 2's probability that the image shows what you typed.

Results are sorted by the higher of the two, with a small bonus when both match. So an image with your exact words
in it (like "micro1" on a certificate) or one that clearly shows what you typed (like a sunset) comes first.
OCR's common look-alike mistakes are handled too: searching `micro1` also finds text read as `microl`.

The constants are at the top of `snapfind/search.py` if you want to tune them.

## Troubleshooting

| Problem | Fix |
|---|---|
| Safari says it can't connect to the server | SnapFind isn't running. Look at the Terminal window for the error, and keep that window open while you use SnapFind. |
| `SnapFind needs Python 3.11 or newer` | Install Python 3.12 (see Requirements), then run `./run.sh` again. It rebuilds `.venv` by itself. |
| `python3 --version` still says 3.9 after installing 3.12 | That's normal: macOS keeps its own Python, and the new one is called `python3.12`. `run.sh` finds it by itself. If `python3.12` says "command not found" in VS Code's terminal, quit VS Code with Cmd+Q and reopen it. |
| python.org has no Mac installer for the newest 3.12 release | Newer 3.12 releases only get security fixes and ship as source code. Any 3.12 release that has a macOS installer works, or use `brew install python@3.12`. |
| `TypeError: unsupported operand type(s) for \|` | `.venv` was made with Python 3.9. Run `rm -rf .venv` and then `./run.sh`. |
| `Port 8000 is already in use` | SnapFind is already running in another window. Stop it, or run `./run.sh --port 8001` and open http://localhost:8001. |
| `permission denied: ./run.sh` | Run `chmod +x run.sh` once, or start it with `sh run.sh`. |
| 0 images indexed | Allow Terminal to access your folders: System Settings → Privacy & Security → Files and Folders. Then click **Scan for changes** in Settings. |

## Notes

- The server listens only on `127.0.0.1`. Requests from other websites, and requests with a non-localhost `Host` header, are refused.

## License

MIT. See [LICENSE](LICENSE). The SigLIP 2 model weights are released by Google under Apache 2.0.

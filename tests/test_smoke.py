"""End-to-end check on sample images: index, skip unchanged, text search, visual search, API, watcher.

Run: .venv/bin/python -m pytest -s tests
(First run downloads the CLIP weights, ~600 MB.)
"""
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    home = tmp_path_factory.mktemp("home")
    imgs = tmp_path_factory.mktemp("images")
    os.environ["SNAPFIND_HOME"] = str(home)
    os.environ["SNAPFIND_NO_BACKGROUND"] = "1"
    import make_samples

    made = make_samples.make(imgs)

    from snapfind import config, db

    config.save({"folders": [str(imgs)]})
    db.init()
    return imgs, made


def top_names(results, n=1):
    return [r["name"] for r in results[:n]]


def test_index_and_skip(env):
    imgs, made = env
    from snapfind import db
    from snapfind.indexer import Indexer

    ix = Indexer()
    paths = [str(imgs / n) for n in made]
    t = time.time()
    n = ix._process([(p, False) for p in paths])
    print(f"\nindexed {n} images in {time.time() - t:.1f}s")
    assert n == len(made) == db.count()

    # Unchanged files are skipped on a second pass.
    assert ix._process([(p, False) for p in paths]) == 0
    assert ix.scan()["queued"] == 0

    row = [r for r in db.recent(50) if r["path"].endswith("Screenshot error.png")][0]
    print("OCR text:", repr(row["ocr_text"]))
    assert "pandas" in row["ocr_text"]


@pytest.mark.parametrize("query,expected", [
    ("pandas", "Screenshot error.png"),
    ("invoice total", "Screenshot invoice.png"),
    ("espres", "Screenshot wifi.png"),          # prefix match while typing
    ("orion meeting", "Screenshot chat.png"),
])
def test_text_search(env, query, expected):
    from snapfind.search import search

    res = search(query)
    print(f"\n{query!r} -> {[(r['name'], r['match'], r['score']) for r in res[:3]]}")
    assert top_names(res) == [expected]
    assert res[0]["match"] in ("text", "both")
    assert "<mark>" in res[0]["snippet"]


@pytest.mark.parametrize("query,expected", [
    ("a penguin", "IMG_0001.heic"),
    ("bird in the snow", "IMG_0001.heic"),
    ("guitar", "IMG_0002.heic"),
    ("yellow flower", "IMG_0003.heic"),
    ("striped animal", "IMG_0004.heic"),
    ("piano keys", "IMG_0005.heic"),
    ("a dog in the park", None),  # nothing matches: filler words must not pull in the chat screenshot
])
def test_visual_search(env, query, expected):
    from snapfind.search import search

    res = search(query)
    print(f"\n{query!r} -> {[(r['name'], r['match'], r['score']) for r in res[:3]]}")
    if expected is None:
        assert all(r["match"] == "visual" for r in res)
    else:
        assert top_names(res) == [expected]


def test_api_and_delete(env):
    imgs, made = env
    from fastapi.testclient import TestClient

    from snapfind import db
    from snapfind.server import app, indexer

    with TestClient(app) as client:
        r = client.get("/api/search", params={"q": "pandas"}).json()
        assert r["results"][0]["name"] == "Screenshot error.png"
        thumb = client.get(f"/api/thumb/{r['results'][0]['id']}")
        assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"
        heic = client.get("/api/search", params={"q": "penguin"}).json()["results"][0]
        assert client.get(f"/api/thumb/{heic['id']}").status_code == 200

        assert client.get("/api/status").json()["indexed"] == len(made)
        assert client.get("/").status_code == 200 and client.get("/settings").status_code == 200

        # Cross-site POSTs are refused; bad actions are rejected (without opening anything).
        bad = client.post(f"/api/open/{heic['id']}", json={"action": "open"}, headers={"origin": "https://evil.example"})
        assert bad.status_code == 403
        assert client.post(f"/api/open/{heic['id']}", json={"action": "rm"}).status_code == 400

        # Add / remove folder via settings API.
        extra = imgs.parent / "extra_folder"
        extra.mkdir(exist_ok=True)
        assert any(f["path"] == str(extra.resolve()) for f in client.post("/api/folders", json={"path": str(extra)}).json()["folders"])
        assert not any(f["path"] == str(extra.resolve()) for f in client.request("DELETE", "/api/folders", json={"path": str(extra.resolve())}).json()["folders"])

        # Deleted files drop out of the index on the next scan.
        victim = imgs / "Screenshot chat.png"
        backup = victim.read_bytes()
        victim.unlink()
        indexer.scan()
        assert db.count() == len(made) - 1
        assert db.get_state(str(victim)) is None
        victim.write_bytes(backup)
        indexer.index_now(str(victim))
        assert db.count() == len(made)


def test_watcher_picks_up_new_screenshot(env):
    imgs, made = env
    from PIL import Image, ImageDraw

    from snapfind.indexer import Indexer
    from snapfind.search import search
    from snapfind.watcher import Watcher

    ix = Indexer()
    ix.start()
    w = Watcher(ix)
    w.start([str(imgs)])
    try:
        time.sleep(0.5)
        # Mimic macOS: write a hidden temp file, then rename it.
        img = Image.new("RGB", (900, 200), "white")
        import make_samples
        ImageDraw.Draw(img).text((30, 70), "Flight UA 917 boarding gate B42", fill="black", font=make_samples._font(36))
        tmp = imgs / ".Screenshot new.png"
        img.save(tmp)
        os.rename(tmp, imgs / "Screenshot new.png")

        deadline = time.time() + 30
        while time.time() < deadline:
            res = search("boarding gate")
            if res and res[0]["name"] == "Screenshot new.png":
                break
            time.sleep(0.5)
        print(f"\nwatcher -> {top_names(search('boarding gate'))}")
        assert top_names(search("boarding gate")) == ["Screenshot new.png"]
    finally:
        w.stop()
        ix.stop()

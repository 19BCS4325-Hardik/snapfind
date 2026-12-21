"""End-to-end check on sample images: index, skip unchanged, text search, visual search, API, watcher.

Run: .venv/bin/python -m pytest -s tests
(First run downloads the SigLIP 2 weights, ~1.5 GB, unless ./run.sh already did.)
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
    t = time.time()
    assert ix.scan()["queued"] == len(made)
    assert db.progress() == {"total": len(made), "visual_todo": len(made), "text_todo": len(made), "failed": 0}
    n = ix.run_until_idle()
    print(f"\nindexed {len(made)} images ({n} pass steps) in {time.time() - t:.1f}s")
    assert db.count() == len(made)
    assert db.progress()["visual_todo"] == 0 and db.progress()["text_todo"] == 0

    # Unchanged files are skipped on a second scan.
    assert ix.scan()["queued"] == 0
    assert ix.run_once() == 0
    ix.stop()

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
        indexer.enqueue(str(victim))
        indexer.run_until_idle()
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


def test_folder_rules():
    from snapfind import config

    home = config.HOME
    whole = [{"path": home, "recursive": True}]
    assert config.is_watched(f"{home}/Pictures/trip/a.jpg", whole)
    assert not config.is_watched(f"{home}/Library/Caches/a.png", whole)       # system data skipped
    assert not config.is_watched(f"{home}/code/node_modules/x/a.png", whole)  # junk dirs skipped
    assert not config.is_watched(f"{home}/.cache/a.png", whole)               # hidden dirs skipped
    assert not config.is_watched(f"{home}/Pictures/notes.txt", whole)         # not an image

    top = [{"path": f"{home}/Downloads", "recursive": False}]
    assert config.is_watched(f"{home}/Downloads/shot.png", top)
    assert not config.is_watched(f"{home}/Downloads/dataset/img1.png", top)   # subfolder excluded
    assert not config.is_watched(f"{home}/Desktop/shot.png", top)             # other folder excluded


def test_top_level_only_and_purge(env, tmp_path):
    imgs, made = env
    from PIL import Image

    from snapfind import config, db
    from snapfind.indexer import Indexer, count_images

    root = tmp_path / "dl"
    (root / "dataset").mkdir(parents=True)
    for p in (root / "top.png", root / "dataset" / "a.png", root / "dataset" / "b.png"):
        Image.new("RGB", (200, 200), "red").save(p)
    root = config.normalize_folder(str(root))
    assert count_images(root, recursive=True)["count"] == 3
    assert count_images(root, recursive=False)["count"] == 1

    saved = config.load()
    try:
        config.save({"folders": saved["folders"] + [{"path": root, "recursive": False}]})
        ix = Indexer()
        before = db.progress()["visual_todo"]
        ix.scan()
        assert db.progress()["visual_todo"] == before + 1           # only top.png, not the subfolder
        assert db.get_state(f"{root}/top.png") and not db.get_state(f"{root}/dataset/a.png")
        ix.enqueue(f"{root}/dataset/a.png")                          # watcher event for an excluded file
        assert not db.get_state(f"{root}/dataset/a.png")

        # Remove the folder before its images are processed: the pending work must be dropped.
        config.save(saved)
        assert ix.purge_unwatched() == 1
        assert db.get_state(f"{root}/top.png") is None
        assert db.progress()["visual_todo"] == before
        ix.stop()
    finally:
        config.save(saved)


def test_setup_api(env, tmp_path):
    imgs, made = env
    from fastapi.testclient import TestClient

    from snapfind import config
    from snapfind.server import app

    saved = config.load()
    try:
        config.save({"folders": [], "setup_done": False})
        with TestClient(app) as client:
            assert client.get("/api/status").json()["setup_done"] is False
            assert client.get("/setup").status_code == 200
            sugg = client.get("/api/suggestions").json()
            assert os.path.isdir(sugg["screenshots"]) and sugg["home"] == config.HOME

            est = client.get("/api/estimate", params={"path": str(imgs), "recursive": False}).json()
            assert est["count"] == len([f for f in os.listdir(imgs) if config.is_image(f)])
            assert client.get("/api/estimate", params={"path": "/no/such/dir"}).status_code == 400
            assert client.post("/api/setup", json={"folders": []}).status_code == 400

            r = client.post("/api/setup", json={"folders": [{"path": str(imgs), "recursive": False}]}).json()
            assert r["folders"][0]["recursive"] is False
            assert client.get("/api/status").json()["setup_done"] is True

            r = client.patch("/api/folders", json={"path": str(imgs), "recursive": True}).json()
            assert r["folders"][0]["recursive"] is True
    finally:
        config.save(saved)


def test_bad_files_big_photos_and_model_switch(env, tmp_path):
    imgs, made = env
    from PIL import Image, ImageDraw

    import make_samples
    from snapfind import clip_model, config, db
    from snapfind.indexer import Indexer
    from snapfind.search import search

    extra = tmp_path / "extra"
    extra.mkdir()
    (extra / "broken.png").write_bytes(b"this is not an image")   # corrupt file
    Image.new("RGB", (20, 20), "blue").save(extra / "icon.png")     # too small to bother with
    big = Image.new("RGB", (6000, 4000), "white")                    # big camera-sized JPEG with text
    ImageDraw.Draw(big).text((400, 1800), "Parking level 3 spot 117", fill="black", font=make_samples._font(220))
    big.save(extra / "IMG_9001.jpg", quality=90)

    saved = config.load()
    try:
        config.save({"folders": saved["folders"] + [{"path": str(extra), "recursive": True}]})
        ix = Indexer()
        before = db.count()
        ix.scan()
        ix.run_until_idle()
        p = db.progress()
        assert p["failed"] == 2 and p["visual_todo"] == 0 and p["text_todo"] == 0
        assert db.count() == before + 1                       # only the big photo was added
        assert search("parking spot")[0]["name"] == "IMG_9001.jpg"
        assert all(r["name"] not in ("broken.png", "icon.png") for r in search(""))

        # Switching the model recomputes every vector automatically.
        db.set_meta("model", "some-old-model:tag")
        ix2 = Indexer()
        assert ix2.run_once() > 0 and db.get_meta("model") == clip_model.model_id()
        ix2.run_until_idle()
        assert db.progress()["visual_todo"] == 0
        ix.stop(); ix2.stop()
    finally:
        config.save(saved)
        Indexer().purge_unwatched()


def test_search_survives_ocr_lookalikes(env, tmp_path):
    """OCR often reads the digit 1 as the letter l: "micro1.ai" -> "microl.ai". Searching micro1 must still find it."""
    imgs, made = env
    import shutil
    import time as _t

    from snapfind import config, db
    from snapfind.search import ocr_variants, search

    assert ocr_variants("micro1") == ["micro1", "microl", "microi"]
    assert ocr_variants("M1") == ["M1"] and ocr_variants("hello") == ["hello"] and ocr_variants("2026") == ["2026"]

    folder = tmp_path / "certs"
    folder.mkdir()
    cert = folder / "certificate.jpg"
    shutil.copy(imgs / "Screenshot invoice.png", cert)
    saved = config.load()
    try:
        config.save({"folders": saved["folders"] + [{"path": str(folder), "recursive": False}]})
        st = cert.stat()
        db.register([(str(cert), st.st_mtime, st.st_size, st.st_mtime)], _t.time())
        with db.session() as c:
            img_id = c.execute("SELECT id FROM images WHERE path=?", (str(cert),)).fetchone()["id"]
        # The kind of text Vision produces for a certificate body (1 misread as l):
        db.save_text([(img_id, st.st_mtime, "This is to certify that\nAlex Doe\nduring microl's Al interview\n"
                       "Became certified at microl.ai/apply-as-talent", cert.name)])
        for q in ("micro1", "Micro1", "micro1 certified", "micro1.ai"):
            res = search(q)
            assert res and res[0]["name"] == "certificate.jpg", (q, [r["name"] for r in res[:3]])
            assert "<mark>microl" in res[0]["snippet"]
    finally:
        config.save(saved)
        db.delete_paths([str(cert)])


def test_stuck_or_crashing_worker_is_skipped(monkeypatch):
    """A file that hangs or kills its worker must be skipped, not freeze indexing."""
    import hang_worker
    from snapfind import indexer as ix_mod

    monkeypatch.setattr(ix_mod, "BATCH_TIMEOUT", 3)
    monkeypatch.setattr(ix_mod, "PER_FILE_TIMEOUT", 0)
    monkeypatch.setattr(ix_mod, "FILE_TIMEOUT", 3)
    ix = ix_mod.Indexer(num_workers=2)
    try:
        t = time.time()
        out = ix._map(hang_worker.process, ["a.png", "hang.png", "b.png", "crash.png", "c.png"])
        print(f"\nrecovered in {time.time() - t:.1f}s: {out}")
        assert [o.get("text") for o in out] == ["a.png", None, "b.png", None, "c.png"]
        assert out[1]["error"] == "timed out" and out[3]["error"] == "crashed the decoder"
        assert time.time() - t < 30
        assert ix._map(hang_worker.process, ["d.png"]) == [{"text": "d.png"}]  # workers usable again
    finally:
        ix.stop()

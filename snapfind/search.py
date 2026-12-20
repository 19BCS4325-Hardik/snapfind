"""Hybrid search: FTS5 text matches + CLIP similarity, merged into one ranking."""
import html
import os
import re

import numpy as np

from . import clip_model, db

HL_START, HL_END = "\x02", "\x03"

# Weights for the combined score. Each part is scaled to 0..1 first.
TEXT_WEIGHT = 0.6
CLIP_WEIGHT = 0.4
# CLIP cosine similarity for ViT-B-32: unrelated pairs sit around 0.05-0.15, good matches 0.25+.
CLIP_FLOOR = 0.17      # ignore anything below this
CLIP_FULL = 0.30       # treat this or above as a perfect visual match
CLIP_MARGIN = 0.07     # keep only CLIP hits within this distance of the best one
CANDIDATES = 200
OR_PENALTY = 0.5  # partial (any-word) text matches count for less than all-words matches

STOPWORDS = set("""a an and are as at be by for from has have i in is it its of on or that the this to was
were will with my me you your we our what where when who how show find photo picture image screenshot""".split())


def _fts_query(q: str, op: str) -> str | None:
    terms = re.findall(r"\w+", q, flags=re.UNICODE)
    if op == "OR":  # loose fallback: ignore filler words so "a dog in the park" doesn't match every "the"
        terms = [t for t in terms if t.lower() not in STOPWORDS and len(t) > 2]
    if not terms:
        return None
    parts = ['"%s"' % t.replace('"', '""') for t in terms]
    parts[-1] += "*"  # prefix-match the last word so results appear while typing
    return f" {op} ".join(parts)


def _text_hits(q: str) -> tuple[dict[int, tuple[float, str]], float]:
    """Return ({id: (bm25, raw snippet)}, weight); tries AND first, then OR if nothing matched."""
    for op in ("AND", "OR"):
        fq = _fts_query(q, op)
        if not fq:
            continue
        with db.session() as c:
            rows = c.execute(
                f"SELECT rowid, bm25(images_fts, 1.0, 0.3) AS score, "
                f"snippet(images_fts, 0, ?, ?, '…', 20) AS snip "
                f"FROM images_fts WHERE images_fts MATCH ? ORDER BY score LIMIT ?",
                (HL_START, HL_END, fq, CANDIDATES),
            ).fetchall()
        if rows:
            weight = TEXT_WEIGHT if op == "AND" else TEXT_WEIGHT * OR_PENALTY
            return {r["rowid"]: (r["score"], r["snip"]) for r in rows}, weight
    return {}, 0.0


def _clip_hits(q: str) -> dict[int, float]:
    ids, mat = db.vectors()
    if len(ids) == 0:
        return {}
    qv = clip_model.embed_text(q)
    if qv is None or qv.shape[0] != mat.shape[1]:
        return {}
    sims = mat @ qv
    order = np.argsort(-sims)[:CANDIDATES]
    best = float(sims[order[0]])
    cutoff = max(CLIP_FLOOR, best - CLIP_MARGIN)
    return {int(ids[i]): float(sims[i]) for i in order if sims[i] >= cutoff}


def render_snippet(raw: str) -> str:
    """HTML-escape a snippet and turn the FTS highlight markers into <mark> tags."""
    return html.escape(raw).replace(HL_START, "<mark>").replace(HL_END, "</mark>")


def _preview(text: str, n: int = 140) -> str:
    text = " ".join(text.split())
    return html.escape(text[:n] + ("…" if len(text) > n else ""))


def _result(row, score=None, snippet=None, match=None):
    return {
        "id": row["id"],
        "path": row["path"],
        "name": os.path.basename(row["path"]),
        "taken": row["taken"],
        "width": row["width"],
        "height": row["height"],
        "snippet": snippet if snippet is not None else _preview(row["ocr_text"] or ""),
        "match": match,
        "score": round(score, 4) if score is not None else None,
    }


def search(q: str, limit: int = 60) -> list[dict]:
    q = (q or "").strip()
    if not q:
        return [_result(r) for r in db.recent(limit)]

    text, text_weight = _text_hits(q)
    visual = _clip_hits(q)

    scores: dict[int, float] = {}
    if text:
        best = min(s for s, _ in text.values())  # bm25: more negative = better
        for i, (s, _) in text.items():
            scores[i] = text_weight * (s / best if best else 1.0)
    for i, sim in visual.items():
        c = min(1.0, max(0.0, (sim - CLIP_FLOOR) / (CLIP_FULL - CLIP_FLOOR)))
        scores[i] = scores.get(i, 0.0) + CLIP_WEIGHT * c

    ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:limit]
    out = []
    for img_id, score in ranked:
        row = db.get(img_id)
        if not row:
            continue
        in_text, in_vis = img_id in text, img_id in visual
        match = "both" if in_text and in_vis else ("text" if in_text else "visual")
        snippet = render_snippet(text[img_id][1]) if in_text else None
        out.append(_result(row, score, snippet, match))
    return out

"""Hybrid search: OCR text matches (FTS5) + visual similarity, merged into one ranking.

Each image gets a text score and a visual score, both 0..1, and is ranked by the stronger of the
two plus a small bonus when both agree. So an image that has your exact words written in it, or
one that clearly shows what you typed, comes first.
"""
import html
import os
import re

import numpy as np

from . import clip_model, db

HL_START, HL_END = "\x02", "\x03"

# Text score: an image containing every word you typed scores 0.6..0.9 (better bm25 = higher);
# one containing only some of the words scores at most OR_MAX.
TEXT_ALL_MIN, TEXT_ALL_MAX = 0.6, 0.9
OR_MAX = 0.35
BOTH_BONUS = 0.1       # extra when text and visual both match

# Visual score from SigLIP's calibrated match probability p, on a log scale:
# p = 1e-4 -> 0, 1e-2 -> 0.5, 1 -> 1. (Right images score p ~ 0.4; the best wrong one ~ 0.001.)
P_FLOOR = 1e-4
VISUAL_MIN = 0.25      # ignore visual matches below this (p < ~1e-3)
VISUAL_MARGIN = 0.35   # and those far below the best visual match for this search
VISUAL_WEAK = 0.05     # when nothing is confident, still show the clear best ones above this (p > ~1.6e-4)

# Fallback for CLIP models (no calibration): raw cosine similarity mapped linearly.
CLIP_FLOOR = 0.17      # unrelated pairs sit around 0.05-0.15
CLIP_FULL = 0.30       # good matches 0.25+
CANDIDATES = 200

STOPWORDS = set("""a an and are as at be by for from has have i in is it its of on or that the this to was
were will with my me you your we our what where when who how show find photo picture image screenshot""".split())


def _fts_query(q: str, op: str) -> str | None:
    terms = re.findall(r"\w+", q, flags=re.UNICODE)
    if op == "OR":  # loose fallback: ignore filler words so "a dog in the park" doesn't match every "the"
        terms = [t for t in terms if t.lower() not in STOPWORDS and len(t) > 2]
    if not terms:
        return None
    parts = []
    for i, t in enumerate(terms):
        star = "*" if i == len(terms) - 1 else ""  # prefix-match the last word so results appear while typing
        variants = ['"%s"%s' % (v.replace('"', '""'), star) for v in ocr_variants(t)]
        parts.append(variants[0] if len(variants) == 1 else "(" + " OR ".join(variants) + ")")
    return f" {op} ".join(parts)


# OCR often confuses these look-alikes, e.g. reads "micro1.ai" as "microl.ai".
_LOOKALIKES = {"1": "li", "0": "o"}


def ocr_variants(term: str) -> list[str]:
    """The term plus spellings OCR might have produced, for words that mix letters with 1 or 0.

    "micro1" -> ["micro1", "microl", "microi"]. Plain words, plain numbers and words shorter
    than 4 characters are left alone.
    """
    if len(term) < 4 or not (re.search(r"[^\W\d_]", term) and re.search(r"[10]", term)):
        return [term]  # short terms would match too much ("Mi*")
    out = [term]
    for digit, letters in _LOOKALIKES.items():
        if digit in term:
            out += [v.replace(digit, ch) for v in list(out) for ch in letters]
    seen = []
    for v in out:
        if v not in seen:
            seen.append(v)
    return seen[:8]


def _text_hits(q: str) -> tuple[dict[int, tuple[float, str]], bool]:
    """Return ({id: (bm25, raw snippet)}, all_words); tries AND first, then OR if nothing matched."""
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
            return {r["rowid"]: (r["score"], r["snip"]) for r in rows}, op == "AND"
    return {}, False


def visual_scores(sims: np.ndarray) -> np.ndarray:
    """Turn cosine similarities into 0..1 visual scores (see the constants above)."""
    p = clip_model.match_probability(sims)
    if p is not None:
        return np.clip((np.log10(np.maximum(p, 1e-12)) - np.log10(P_FLOOR)) / -np.log10(P_FLOOR), 0.0, 1.0)
    return np.clip((sims - CLIP_FLOOR) / (CLIP_FULL - CLIP_FLOOR), 0.0, 1.0)


def _visual_hits(q: str) -> dict[int, float]:
    """{image id: visual score} for the images that plausibly show what q describes."""
    ids, mat = db.vectors()
    if len(ids) == 0:
        return {}
    qv = clip_model.embed_text(q)
    if qv is None or qv.shape[0] != mat.shape[1]:
        return {}
    sims = mat @ qv
    order = np.argsort(-sims)[:CANDIDATES]
    scores = visual_scores(sims[order])
    best = float(scores[0])
    if best >= VISUAL_MIN:
        cutoff = max(VISUAL_MIN, best - VISUAL_MARGIN)
    else:
        # Nothing is a confident match (e.g. "bird in the snow" for a penguin photo without snow),
        # but the clear best ones are still worth showing.
        cutoff = max(VISUAL_WEAK, best - VISUAL_MARGIN / 3)
    return {int(ids[i]): float(v) for i, v in zip(order, scores) if v >= cutoff}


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

    text, all_words = _text_hits(q)
    visual = _visual_hits(q)

    tscore: dict[int, float] = {}
    if text:
        best = min(s for s, _ in text.values())  # bm25: more negative = better
        for i, (s, _) in text.items():
            rel = s / best if best else 1.0
            tscore[i] = TEXT_ALL_MIN + (TEXT_ALL_MAX - TEXT_ALL_MIN) * rel if all_words else OR_MAX * rel
    scores = {}
    for i in set(tscore) | set(visual):
        t, v = tscore.get(i, 0.0), visual.get(i, 0.0)
        scores[i] = max(t, v) + BOTH_BONUS * min(t, v)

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

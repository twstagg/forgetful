"""Trivial tag generators, used to establish a floor.

None of these read the bookmark's meaning. They exist so that a real
generator is measured against a number rather than against an impression.
The three required by the evaluation brief are:

  empty          predict nothing
  top_k_prior    predict the k most frequent visible tags for every bookmark
  nearest_text   predict the tags of the most similar visible bookmark

A random-from-vocabulary generator is included as a fourth floor, because
"better than empty" is a low bar and it is worth knowing what pure guessing
from the label vocabulary already scores.

Every generator may only use labels from the reference (visible) set. The
scored bookmarks' own tags are never consulted, so the numbers are not
contaminated by the answers.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections.abc import Sequence

from .corpus import Bookmark, tokens

_SCHEME = re.compile(r"^(?:https?|ftp)://")
_WWW = re.compile(r"^www\.")


def predict_empty(bookmarks: Sequence[Bookmark]) -> dict[str, list[str]]:
    """Predict no tags for every bookmark.

    This is the do-nothing floor. With empty predictions, precision is 0 by
    the convention in metrics.py, recall is 0 and F1 is 0. If a generator
    cannot beat this it has not produced a usable tag set.
    """
    return {b.id: [] for b in bookmarks}


def top_k_tags(reference: Sequence[Bookmark], k: int) -> list[str]:
    """The k most frequent comparison-form tags in the reference set.

    Ties are broken alphabetically so the order is deterministic and does
    not depend on dictionary insertion order.
    """
    counts: dict[str, int] = {}
    for b in reference:
        for t in b.tags_norm:
            counts[t] = counts.get(t, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [t for t, _ in ranked[:k]]


def predict_top_k(
    bookmarks: Sequence[Bookmark],
    reference: Sequence[Bookmark],
    k: int,
) -> dict[str, list[str]]:
    """Predict the same k most frequent tags for every bookmark.

    This is the strategy the brief warns about: if it scores respectably,
    the corpus is dominated by a small stable taxonomy and a frequency prior
    is doing the work. On a long-tailed corpus it should collapse, and the
    size of the collapse is the finding.

    It gets one thing right by construction: every prediction is a real tag,
    so precision has a chance. It reads nothing about the bookmark, so its
    recall is capped at the share of assignments held by those k tags.
    """
    chosen = top_k_tags(reference, k)
    return {b.id: list(chosen) for b in bookmarks}


def _doc_tokens(b: Bookmark) -> list[str]:
    """Text a tag generator is allowed to read: title and URL word tokens.

    The URL is included because a bookmark is a link and its address is part
    of the input. It is not a label leak: the gold tags are never touched.
    """
    url = _WWW.sub("", _SCHEME.sub("", b.url))
    return tokens(b.title + " " + url)


class TextIndex:
    """Sparse TF-IDF cosine index over titles and URLs, standard library only.

    Built once per evaluation. Cosine similarity is used rather than edit
    distance because 259 held-out bookmarks against about 1000 reference
    bookmarks is roughly 260k pairs, and SequenceMatcher at that volume is
    slow and no more meaningful for bag-of-words text.
    """

    def __init__(self, docs: Sequence[Bookmark]):
        self.ids = [d.id for d in docs]
        self.vectors: list[dict[str, float]] = []
        df: dict[str, int] = {}
        raw: list[dict[str, int]] = []
        for d in docs:
            counts: dict[str, int] = {}
            for t in _doc_tokens(d):
                counts[t] = counts.get(t, 0) + 1
            raw.append(counts)
            for t in counts:
                df[t] = df.get(t, 0) + 1

        n = len(docs)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self.inverted: dict[str, list[tuple[int, float]]] = {}
        for i, counts in enumerate(raw):
            vec: dict[str, float] = {}
            for t, c in counts.items():
                w = (1.0 + math.log(c)) * self.idf[t]
                vec[t] = w
            norm = math.sqrt(sum(w * w for w in vec.values())) or 1.0
            vec = {t: w / norm for t, w in vec.items()}
            self.vectors.append(vec)
            for t, w in vec.items():
                self.inverted.setdefault(t, []).append((i, w))

    def _query(self, b: Bookmark) -> dict[str, float]:
        counts: dict[str, int] = {}
        for t in _doc_tokens(b):
            counts[t] = counts.get(t, 0) + 1
        vec = {
            t: (1.0 + math.log(c)) * self.idf.get(t, 1.0)
            for t, c in counts.items()
        }
        norm = math.sqrt(sum(w * w for w in vec.values())) or 1.0
        return {t: w / norm for t, w in vec.items()}

    def nearest(self, b: Bookmark) -> tuple[str | None, float]:
        """Highest-cosine neighbour, excluding the bookmark itself.

        Ties are broken by id so a rerun picks the same neighbour. A target
        with no shared tokens gets the alphabetically first id and a score
        of 0.0, which is arbitrary and is recorded as such in the output.
        """
        q = self._query(b)
        scores: dict[int, float] = {}
        for t, w in q.items():
            for i, w2 in self.inverted.get(t, ()):
                scores[i] = scores.get(i, 0.0) + w * w2
        best_i, best_s = None, 0.0
        for i, s in scores.items():
            if self.ids[i] == b.id:
                continue
            if best_i is None or s > best_s or (s == best_s and self.ids[i] < self.ids[best_i]):
                best_i, best_s = i, s
        if best_i is None:
            candidates = [i for i, bid in enumerate(self.ids) if bid != b.id]
            if not candidates:
                return None, 0.0
            best_i = min(candidates, key=lambda i: self.ids[i])
            best_s = 0.0
        return self.ids[best_i], best_s


def predict_nearest_text(
    bookmarks: Sequence[Bookmark],
    reference: Sequence[Bookmark],
) -> tuple[dict[str, list[str]], dict]:
    """Predict the tags of the most textually similar reference bookmark.

    Similarity is TF-IDF cosine over title and URL tokens. The reference set
    is the visible set only, so this is the literal "previously seen"
    strategy: no held-out label is ever read.

    Returns predictions and diagnostics (mean neighbour similarity, number
    of targets with no shared token).

    Good for: a floor with some signal in it. On a corpus of link
    bookmarks, title vocabulary is genuinely predictive, so this should beat
    the frequency prior on precision even though it can only ever reproduce
    labels that already exist.

    Happily gets wrong: it cannot invent a tag, so its recall is capped at
    held-out tags that some visible bookmark already uses. It is also
    brittle for short titles and for URLs whose path tokens dominate the
    vector, and a near-duplicate URL at the top of the list can make it look
    smarter than it is. Similarity is lexical only; two bookmarks about the
    same subject with different vocabulary look unrelated.
    """
    by_id = {b.id: b for b in reference}
    index = TextIndex(reference)
    preds: dict[str, list[str]] = {}
    sims: list[float] = []
    no_overlap = 0
    for b in bookmarks:
        nid, score = index.nearest(b)
        preds[b.id] = list(by_id[nid].tags_norm) if nid else []
        sims.append(score)
        if score == 0.0:
            no_overlap += 1
    diagnostics = {
        "mean_neighbour_similarity": (sum(sims) / len(sims)) if sims else 0.0,
        "targets_with_no_shared_token": no_overlap,
        "reference_size": len(reference),
    }
    return preds, diagnostics


def predict_random_vocab(
    bookmarks: Sequence[Bookmark],
    reference: Sequence[Bookmark],
    k: int,
    seed: int,
) -> dict[str, list[str]]:
    """k tags drawn uniformly from the reference vocabulary, fixed per item.

    The draw is seeded from (seed, bookmark id), so it is reproducible and
    does not depend on iteration order. This is the true floor: it knows the
    label vocabulary but nothing about which tag belongs to which bookmark.
    """
    vocab = sorted({t for b in reference for t in b.tags_norm})
    out: dict[str, list[str]] = {}
    for b in bookmarks:
        if k >= len(vocab):
            out[b.id] = list(vocab)
            continue
        digest = hashlib.sha256(f"{seed}:{b.id}".encode()).digest()
        # Seeded and reproducible: this is a baseline, not a secret.
        rng = random.Random(int.from_bytes(digest[:8], "big"))  # noqa: S311
        out[b.id] = rng.sample(vocab, k)
    return out

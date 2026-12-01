"""Deterministic, reproducible train/held-out split.

Two properties matter more than statistical elegance:

  1. Re-running the same command produces a byte-identical file. The split is
     therefore derived from a hash of (seed, bookmark id), not from
     random.shuffle, whose algorithm is stable but whose stream depends on
     call order and on how many items precede it.
  2. Both halves cover the whole time span. The archive runs from 2007 to
     2026, and a plain shuffle can, by chance, put most of one decade in the
     held-out set. Splitting within time quartiles removes that risk for a
     negligible cost in exact 80/20 proportionality.

The split file holds opaque ids, counts and configuration. It contains no
title, URL or tag, so it is safe to keep next to the code.

Naming: "visible" is the labelled set a generator may be shown. "heldout"
is the set it may not see and the set that produces the reported score.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence

from .corpus import Bookmark, Corpus

SPLIT_VERSION = 1


def _order_key(seed: int, bookmark_id: str) -> str:
    """Stable pseudo-random rank, independent of input order."""
    return hashlib.sha256(f"{seed}:{bookmark_id}".encode()).hexdigest()


def _era_strata(bookmarks: Sequence[Bookmark]) -> list[list[Bookmark]]:
    ordered = sorted(bookmarks, key=lambda b: (b.created_at, b.id))
    n = len(ordered)
    if n == 0:
        return []
    bounds = [0, n // 4, n // 2, (3 * n) // 4, n]
    return [list(ordered[bounds[i]:bounds[i + 1]]) for i in range(4)]


def make_split(
    corpus: Corpus,
    seed: int,
    visible_fraction: float = 0.8,
    stratified: bool = True,
) -> dict:
    """Partition the labelled corpus into visible and held-out ids.

    Untagged bookmarks are excluded before splitting. They carry no label,
    so they belong to neither the development set nor the test set.
    """
    if not 0.0 < visible_fraction < 1.0:
        raise ValueError("visible_fraction must be strictly between 0 and 1")

    labelled = list(corpus.labelled)
    strata = _era_strata(labelled) if stratified else [labelled]

    visible: list[str] = []
    heldout: list[str] = []
    per_stratum = []
    for chunk in strata:
        ranked = sorted(chunk, key=lambda b: _order_key(seed, b.id))
        take = int(round(visible_fraction * len(ranked)))
        # Both sides must be non-empty for a stratum to be scoreable, but a
        # four-item stratum cannot satisfy every fraction. Clamp rather than
        # silently drop it.
        take = max(0, min(len(ranked), take))
        if 0 < take < len(ranked):
            visible.extend(b.id for b in ranked[:take])
            heldout.extend(b.id for b in ranked[take:])
        elif take == 0:
            heldout.extend(b.id for b in ranked)
        else:
            visible.extend(b.id for b in ranked)
        per_stratum.append(
            {"total": len(ranked), "visible": take, "heldout": len(ranked) - take},
        )

    visible.sort()
    heldout.sort()
    _verify(corpus, visible, heldout)

    return {
        "split_version": SPLIT_VERSION,
        "seed": seed,
        "visible_fraction": visible_fraction,
        "stratified_by_time_quartile": stratified,
        "archive_sha256": corpus.source_sha256,
        "counts": {
            "corpus_total": len(corpus.bookmarks),
            "excluded_untagged": len(corpus.bookmarks) - len(corpus.labelled),
            "labelled": len(labelled),
            "visible": len(visible),
            "heldout": len(heldout),
        },
        "per_stratum": per_stratum,
        "visible": visible,
        "heldout": heldout,
    }


def _verify(corpus: Corpus, visible: Sequence[str], heldout: Sequence[str]) -> None:
    v, h = set(visible), set(heldout)
    if v & h:
        raise AssertionError("split is not disjoint")
    expected = {b.id for b in corpus.labelled}
    if v | h != expected:
        missing = len(expected - (v | h))
        extra = len((v | h) - expected)
        raise AssertionError(f"split does not cover the labelled corpus ({missing} missing, {extra} extra)")
    if len(visible) != len(v) or len(heldout) != len(h):
        raise AssertionError("split contains duplicate ids")


def write_split(path: str, split: dict) -> None:
    """Write atomically, with sorted keys, so reruns diff to nothing."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(split, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)


def read_split(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        split = json.load(fh)
    if split.get("split_version") != SPLIT_VERSION:
        raise ValueError(
            f"split version {split.get('split_version')} is not {SPLIT_VERSION}",
        )
    return split


def split_coverage(corpus: Corpus, split: dict) -> dict:
    """What the held-out set can possibly score, given the visible labels.

    A tag generator that may only use the visible vocabulary has a hard
    ceiling on recall: any held-out tag it has never seen cannot be
    produced. This reports that ceiling rather than letting it hide inside
    an unexplained recall figure.
    """
    by_id = {b.id: b for b in corpus.bookmarks}
    visible_counts: dict[str, int] = {}
    heldout_counts: dict[str, int] = {}
    for bid in split["visible"]:
        for t in by_id[bid].tags_norm:
            visible_counts[t] = visible_counts.get(t, 0) + 1
    for bid in split["heldout"]:
        for t in by_id[bid].tags_norm:
            heldout_counts[t] = heldout_counts.get(t, 0) + 1

    heldout_assignments = sum(heldout_counts.values())
    seen = sum(c for t, c in heldout_counts.items() if t in visible_counts)
    unseen_vocab = [t for t in heldout_counts if t not in visible_counts]
    once_in_visible = {t for t, c in visible_counts.items() if c == 1}
    return {
        "visible_vocabulary": len(visible_counts),
        "heldout_vocabulary": len(heldout_counts),
        "heldout_assignments": heldout_assignments,
        "heldout_assignments_with_visible_label": seen,
        "heldout_assignment_coverage": (
            seen / heldout_assignments if heldout_assignments else 0.0
        ),
        "heldout_tags_absent_from_visible": len(unseen_vocab),
        "heldout_tags_only_once_in_visible": sum(
            1 for t, c in heldout_counts.items() if visible_counts.get(t) == 1
        ),
        "visible_tags_used_once": len(once_in_visible),
    }

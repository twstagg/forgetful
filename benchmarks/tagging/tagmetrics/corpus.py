"""Load and characterise the hand-tagged bookmark archive.

The archive is treated as read-only. Nothing in this module writes to it,
and nothing in this module prints bookmark titles, notes, URLs or tags.
Characterisation returns aggregate numbers only, so its output can be shown
or committed without disclosing the archive's contents.

The unit of ground truth is one bookmark and the set of tags its owner
applied to it by hand. Tags are the label. Everything else in the record is
input a tag generator would be allowed to see.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

# Timestamps in the export are Unix seconds. A millisecond export would land
# far beyond this bound (about year 5138), so the check is unambiguous.
_MS_THRESHOLD = 100_000_000_000

_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"[a-z0-9]+")


def normalise_tag(tag: str) -> str:
    """Casefold, NFKC-normalise and collapse internal whitespace.

    This is the comparison form used by every metric. It deliberately does
    not stem, strip punctuation or fix spelling: those are handled by the
    soft matcher, and a hard normalisation here would hide the difference
    between "the model got it right" and "the model got it nearly right".
    """
    if not isinstance(tag, str):
        raise TypeError(f"tag must be a string, got {type(tag).__name__}")
    t = unicodedata.normalize("NFKC", tag)
    t = _WS.sub(" ", t).strip()
    return t.casefold()


def stable_id(url: str) -> str:
    """Opaque, deterministic identifier for a bookmark.

    Derived from the URL so it survives re-exports and does not carry the
    title or tags. Sixteen hex characters is ample for a corpus of a few
    thousand items and keeps split files small.
    """
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def _dedupe(items: Iterable[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


@dataclass(frozen=True)
class Bookmark:
    id: str
    created_at: int
    title: str
    url: str
    tags: tuple[str, ...]          # as authored
    tags_norm: tuple[str, ...]     # comparison form, deduplicated

    @property
    def era_year(self) -> int:
        return datetime.fromtimestamp(self.created_at, tz=UTC).year


@dataclass(frozen=True)
class Corpus:
    bookmarks: tuple[Bookmark, ...]
    source_sha256: str
    source_name: str

    @property
    def labelled(self) -> tuple[Bookmark, ...]:
        """Bookmarks that carry at least one tag.

        Untagged bookmarks are not labelled data: an empty tag list is not
        evidence that the correct answer is "no tags", it is evidence that
        the item was never sorted. They are excluded from every scored
        population and reported separately.
        """
        return tuple(b for b in self.bookmarks if b.tags_norm)


def _parse_created(value: int | float) -> int:
    v = int(value)
    if abs(v) >= _MS_THRESHOLD:
        v //= 1000
    return v


def load_archive(path: str) -> Corpus:
    """Read a Karakeep-style export: {"bookmarks": [...]}.

    A bare list of bookmark objects is also accepted, because exports and
    hand-trimmed derivatives differ and the loader should not be the thing
    that stops an evaluation.
    """
    with open(path, "rb") as fh:
        raw = fh.read()
    digest = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw)

    if isinstance(data, dict):
        if "bookmarks" not in data:
            raise ValueError("archive object has no 'bookmarks' key")
        records = data["bookmarks"]
    elif isinstance(data, list):
        records = data
    else:
        raise ValueError(f"archive must be a list or an object, got {type(data).__name__}")

    bookmarks: list[Bookmark] = []
    seen_ids: dict[str, int] = {}
    for i, rec in enumerate(records):
        content = rec.get("content") or {}
        url = content.get("url") or rec.get("url") or ""
        if not url:
            raise ValueError(f"bookmark at index {i} has no URL, cannot derive a stable id")
        bid = stable_id(url)
        if bid in seen_ids:
            # Identical URL twice. Keep both: they may carry different hand
            # tags, which is itself interesting, but make the id unique so
            # split membership stays unambiguous.
            seen_ids[bid] += 1
            bid = f"{bid}-{seen_ids[bid]}"
        else:
            seen_ids[bid] = 0

        authored = list(rec.get("tags") or [])
        if any(not isinstance(t, str) for t in authored):
            raise ValueError(f"bookmark at index {i} has a non-string tag")
        norm = [normalise_tag(t) for t in authored]
        norm = [t for t in norm if t]
        bookmarks.append(
            Bookmark(
                id=bid,
                created_at=_parse_created(rec.get("createdAt") or 0),
                title=(rec.get("title") or ""),
                url=url,
                tags=tuple(authored),
                tags_norm=tuple(_dedupe(norm)),
            ),
        )

    return Corpus(tuple(bookmarks), digest, path.rsplit("/", 1)[-1])


# --------------------------------------------------------------------------- #
# Characterisation
# --------------------------------------------------------------------------- #


def percentile(sorted_values: Sequence[int], p: float) -> int:
    """Nearest-rank percentile. Defined, unlike interpolation, for ties."""
    if not sorted_values:
        return 0
    k = math.ceil(p / 100.0 * len(sorted_values)) - 1
    return int(sorted_values[max(0, min(len(sorted_values) - 1, k))])


def gini(values: Sequence[int]) -> float:
    """Gini coefficient of the tag-frequency distribution, 0 = flat.

    Computed on distinct tags, not on assignments, so it answers "how
    unevenly is vocabulary used" rather than "how uneven are bookmarks".
    """
    s = sorted(values)
    n = len(s)
    total = sum(s)
    if n == 0 or total == 0:
        return 0.0
    weighted = sum((2 * i - n - 1) * v for i, v in enumerate(s, start=1))
    return weighted / (n * total)


def normalised_entropy(values: Sequence[int]) -> float:
    """Shannon entropy over tag frequencies divided by log2(vocabulary size).

    1.0 means every tag is used equally often, 0.0 means one tag takes
    everything. Less sensitive to the head than Gini, and easier to compare
    across corpora with different vocabulary sizes.
    """
    total = sum(values)
    if total <= 0 or len(values) <= 1:
        return 0.0
    h = -sum((c / total) * math.log2(c / total) for c in values if c)
    return h / math.log2(len(values))


def _tag_counts(bookmarks: Sequence[Bookmark]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for b in bookmarks:
        for t in b.tags_norm:
            counts[t] = counts.get(t, 0) + 1
    return counts


def _era_quartiles(bookmarks: Sequence[Bookmark]) -> list[list[Bookmark]]:
    ordered = sorted(bookmarks, key=lambda b: (b.created_at, b.id))
    n = len(ordered)
    if n == 0:
        return []
    bounds = [0, n // 4, n // 2, (3 * n) // 4, n]
    return [list(ordered[bounds[i]:bounds[i + 1]]) for i in range(4)]


def characterise(corpus: Corpus) -> dict:
    """Aggregate description of the ground truth.

    Returns only counts, ratios and distribution shapes. No tag string, no
    title and no URL appears in the result, so this dict is safe to print
    and safe to commit.
    """
    bookmarks = corpus.bookmarks
    labelled = corpus.labelled
    sizes = [len(b.tags_norm) for b in labelled]
    sorted_sizes = sorted(sizes)
    counts = _tag_counts(labelled)
    freqs = list(counts.values())
    sorted_freqs = sorted(freqs, reverse=True)
    total_assignments = sum(freqs)
    vocab = len(counts)

    singles = [c for c in freqs if c == 1]
    le2 = [c for c in freqs if c <= 2]
    le5 = [c for c in freqs if c <= 5]
    le10 = [c for c in freqs if c <= 10]

    def top_share(k: int) -> float:
        return sum(sorted_freqs[:k]) / total_assignments if total_assignments else 0.0

    def tags_for_coverage(frac: float) -> int:
        acc = 0
        for i, c in enumerate(sorted_freqs, start=1):
            acc += c
            if acc / total_assignments >= frac:
                return i
        return vocab

    # Vocabulary churn: distinct tags and within-era singletons per time
    # quartile. A taxonomy that matured over time would show a falling
    # singleton share; a persistent one-offs problem would not.
    eras = []
    for i, chunk in enumerate(_era_quartiles(labelled), start=1):
        era_counts = _tag_counts(chunk)
        era_freqs = list(era_counts.values())
        era_sizes = [len(b.tags_norm) for b in chunk]
        eras.append(
            {
                "era": i,
                "bookmarks": len(chunk),
                "distinct_tags": len(era_counts),
                "assignments": sum(era_freqs),
                "singleton_tags": sum(1 for c in era_freqs if c == 1),
                "singleton_share_of_vocab": (
                    sum(1 for c in era_freqs if c == 1) / len(era_counts)
                    if era_counts else 0.0
                ),
                "mean_tags_per_bookmark": (
                    sum(era_sizes) / len(era_sizes) if era_sizes else 0.0
                ),
            },
        )

    years = sorted({b.era_year for b in labelled})
    per_year = {y: sum(1 for b in labelled if b.era_year == y) for y in years}

    created = [b.created_at for b in labelled]
    span_years = (max(created) - min(created)) / 86400 / 365.25 if created else 0.0

    tag_lengths = [len(t) for t in counts]
    multiword = sum(1 for t in counts if " " in t)

    return {
        "source": corpus.source_name,
        "source_sha256": corpus.source_sha256,
        "bookmarks_total": len(bookmarks),
        "bookmarks_untagged": len(bookmarks) - len(labelled),
        "bookmarks_scored": len(labelled),
        "tag_assignments": total_assignments,
        "distinct_tags": vocab,
        "single_occurrence_tags": len(singles),
        "single_occurrence_share_of_vocab": len(singles) / vocab if vocab else 0.0,
        "single_occurrence_share_of_assignments": (
            len(singles) / total_assignments if total_assignments else 0.0
        ),
        "tags_used_at_most_2": len(le2),
        "tags_used_at_most_5": len(le5),
        "tags_used_at_most_10": len(le10),
        "max_tag_frequency": sorted_freqs[0] if sorted_freqs else 0,
        "mean_tag_frequency": total_assignments / vocab if vocab else 0.0,
        "tag_set_size": {
            "min": min(sizes) if sizes else 0,
            "max": max(sizes) if sizes else 0,
            "mean": (sum(sizes) / len(sizes)) if sizes else 0.0,
            "median": percentile(sorted_sizes, 50),
            "histogram": {
                str(k): sum(1 for s in sizes if s == k) for k in sorted(set(sizes))
            },
            "percentiles": {
                str(p): percentile(sorted_sizes, p)
                for p in (1, 5, 10, 25, 50, 75, 90, 95, 99)
            },
        },
        "skew": {
            "gini": gini(freqs),
            "normalised_entropy": normalised_entropy(freqs),
            "top_k_share_of_assignments": {
                str(k): top_share(k) for k in (1, 3, 5, 10, 20, 50, 100)
            },
            "tags_for_coverage": {
                "50%": tags_for_coverage(0.50),
                "80%": tags_for_coverage(0.80),
                "90%": tags_for_coverage(0.90),
            },
        },
        "time": {
            "first_year": years[0] if years else None,
            "last_year": years[-1] if years else None,
            "span_years": span_years,
            "bookmarks_per_year": {str(k): v for k, v in per_year.items()},
        },
        "eras": eras,
        "tag_string_shape": {
            "min_length": min(tag_lengths) if tag_lengths else 0,
            "max_length": max(tag_lengths) if tag_lengths else 0,
            "mean_length": (sum(tag_lengths) / len(tag_lengths)) if tag_lengths else 0.0,
            "multiword_tags": multiword,
            "multiword_share": multiword / vocab if vocab else 0.0,
        },
    }


def vocabulary(corpus: Corpus) -> set[str]:
    """Every comparison-form tag in the corpus."""
    return set(_tag_counts(corpus.labelled))


def tag_frequencies(bookmarks: Sequence[Bookmark]) -> dict[str, int]:
    """Comparison-form tag counts over the given bookmarks."""
    return _tag_counts(bookmarks)


def tokens(text: str) -> list[str]:
    """Lowercase ASCII word tokens, used for text similarity and soft match.

    Unicode letters outside ASCII are dropped by this tokeniser. That is a
    known limitation, recorded here rather than hidden: a tag whose only
    content is non-Latin script will silently tokenise to nothing.
    """
    return _TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())

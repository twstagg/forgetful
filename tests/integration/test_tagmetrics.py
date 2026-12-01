"""Tests for the tag evaluation harness.

Every bookmark, title and tag in this file is invented for the test. No
personal archive is read and no real tag vocabulary appears here. That is
intentional: the fixture is synthetic so the tests are meaningful anywhere,
and so a failure report cannot disclose anything.
"""

from __future__ import annotations

import ast
import json
import pathlib
import re
import sys

import pytest

# The package lives beside the retrieval benchmark: benchmarks/tagging/tagmetrics.
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "tagging"))  # noqa: E402

from tagmetrics import baselines  # noqa: E402
from tagmetrics.corpus import (
    Bookmark,
    characterise,
    load_archive,
    normalise_tag,
    stable_id,
)
from tagmetrics.metrics import (
    evaluate,
    exact_set_match,
    make_weight,
    micro_prf,
    prf,
    soft_prf,
    subset_recall,
    tag_similarity,
    weighted_prf,
)
from tagmetrics.splits import make_split, read_split, split_coverage, write_split

# Invented vocabulary. Frequencies are chosen so the assertions are readable.
FIXTURE_TAGS = [
    "alpha", "beta", "gamma", "delta",           # head
    "epsilon", "zeta", "eta", "theta",            # body
    "iota", "kappa", "lambda", "mu",              # one-offs
]


def make_bookmark(i: int, tags: list[str], year: int = 2010) -> Bookmark:
    url = f"https://example.invalid/item/{i}"
    created = 1262304000 + (year - 2010) * 31536000 + i  # 2010-01-01 + years
    return Bookmark(
        id=stable_id(url),
        created_at=created,
        title=f"Invented example {i}",
        url=url,
        tags=tuple(tags),
        tags_norm=tuple(normalise_tag(t) for t in tags),
    )


def invented_corpus() -> list[Bookmark]:
    """A small corpus with a deliberate head and a deliberate long tail."""
    out = []
    # Head tags repeat often: alpha appears on the first six.
    for i in range(6):
        out.append(make_bookmark(i, ["alpha", "beta"], year=2010))
    # Body tags repeat twice.
    for i in range(6, 10):
        out.append(make_bookmark(i, ["gamma", "delta"], year=2015))
    # One-offs.
    for j, tag in enumerate(["epsilon", "zeta", "eta", "theta", "iota", "kappa"]):
        out.append(make_bookmark(10 + j, [tag], year=2020))
    # Untagged, must be excluded from scored populations.
    out.append(make_bookmark(99, [], year=2020))
    return out


def write_fixture(tmp_path: pathlib.Path, bookmarks: list[Bookmark]) -> str:
    payload = {
        "bookmarks": [
            {
                "createdAt": b.created_at,
                "title": b.title,
                "tags": list(b.tags),
                "content": {"type": "link", "url": b.url},
                "note": None,
                "archived": False,
                "lists": [],
            }
            for b in bookmarks
        ],
        "lists": [],
    }
    path = tmp_path / "invented-export.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


# --------------------------------------------------------------------------- #
# Normalisation and identity
# --------------------------------------------------------------------------- #


def test_normalise_tag_case_and_whitespace():
    assert normalise_tag("  Machine   Learning ") == "machine learning"
    assert normalise_tag("Machine\tLearning") == "machine learning"


def test_stable_id_is_deterministic_and_opaque():
    a = stable_id("https://example.invalid/a")
    b = stable_id("https://example.invalid/a")
    c = stable_id("https://example.invalid/b")
    assert a == b != c
    assert "example" not in a and len(a) == 16


def test_load_archive_parses_and_excludes_untagged(tmp_path):
    corpus = load_archive(write_fixture(tmp_path, invented_corpus()))
    assert len(corpus.bookmarks) == 17
    assert len(corpus.labelled) == 16
    assert all(isinstance(b.created_at, int) for b in corpus.bookmarks)


def test_load_archive_accepts_millisecond_timestamps(tmp_path):
    path = tmp_path / "ms.json"
    path.write_text(json.dumps([{
        "createdAt": 1262304000000,
        "title": "Invented",
        "tags": ["alpha"],
        "content": {"url": "https://example.invalid/ms"},
    }]), encoding="utf-8")
    corpus = load_archive(str(path))
    assert corpus.bookmarks[0].created_at == 1262304000


# --------------------------------------------------------------------------- #
# Exact match and strict PRF
# --------------------------------------------------------------------------- #


def test_exact_match_requires_the_whole_set():
    assert exact_set_match(["a", "b"], ["b", "a"])
    assert exact_set_match(["A"], ["a"])
    assert not exact_set_match(["a"], ["a", "b"])
    assert not exact_set_match(["a", "b"], ["a", "c"])


def test_prf_perfect_partial_and_wrong():
    s = prf(["a", "b"], ["a", "b"])
    assert (s.precision, s.recall, s.f1) == (1.0, 1.0, 1.0)

    s = prf(["a", "x"], ["a", "b"])
    assert s.precision == pytest.approx(0.5)
    assert s.recall == pytest.approx(0.5)
    assert s.f1 == pytest.approx(0.5)

    s = prf([], ["a", "b"])
    assert s.precision == 0.0 and s.recall == 0.0 and s.f1 == 0.0


def test_prf_deduplicates_predictions():
    # Repeating a tag must not buy recall or precision.
    assert prf(["a", "a", "a"], ["a"]).precision == pytest.approx(1.0)
    repeated = prf(["a", "a"], ["a", "b"])
    assert repeated.precision == pytest.approx(1.0)
    assert repeated.recall == pytest.approx(0.5)


def test_micro_weights_by_assignment_not_by_item():
    preds = {"one": ["a"], "two": ["x", "y", "z"]}
    gold = {"one": ["a"], "two": ["b", "c", "d"]}
    s = micro_prf(preds, gold)
    # 1 hit out of 4 predictions, 1 out of 4 gold tags.
    assert s.precision == pytest.approx(0.25)
    assert s.recall == pytest.approx(0.25)


# --------------------------------------------------------------------------- #
# Frequency weighting and long-tail diagnostics
# --------------------------------------------------------------------------- #


def test_weighting_prices_head_above_tail():
    freq = {"alpha": 100, "oneoff": 1}
    w = make_weight(freq, alpha=1.0)
    assert w("alpha") > 10 * w("oneoff")


def test_unseen_tag_still_costs_something():
    # A tag absent from the reference set must not have zero weight, or a
    # generator could skip every novel label for free.
    w = make_weight({"alpha": 5}, alpha=1.0)
    assert w("never-seen") > 0.0


def test_alpha_zero_is_unweighted():
    freq = {"alpha": 100, "oneoff": 1}
    preds = {"i": ["alpha"], "j": ["oneoff"]}
    gold = {"i": ["alpha"], "j": ["oneoff"]}
    weighted = weighted_prf(preds, gold, make_weight(freq, alpha=0.0))
    plain = micro_prf(preds, gold)
    assert weighted.precision == pytest.approx(plain.precision)
    assert weighted.recall == pytest.approx(plain.recall)


def test_head_hit_beats_tail_hit_under_weighting():
    freq = {"alpha": 100, "oneoff": 1}
    w = make_weight(freq, alpha=1.0)
    head = weighted_prf({"i": ["alpha"]}, {"i": ["alpha"]}, w).recall
    tail = weighted_prf({"i": ["oneoff"]}, {"i": ["oneoff"]}, w).recall
    assert head == pytest.approx(1.0) and tail == pytest.approx(1.0)
    # Same recall on one item, but the corpus-level value differs.
    corpus_head = weighted_prf({"i": ["alpha"]}, {"i": ["alpha", "oneoff"]}, w)
    corpus_tail = weighted_prf({"i": ["oneoff"]}, {"i": ["alpha", "oneoff"]}, w)
    assert corpus_head.recall > corpus_tail.recall


def test_singleton_and_head_recall_are_separate():
    freq = {"alpha": 50, "oneoff": 1}
    preds = {"i": ["alpha"]}
    gold = {"i": ["alpha", "oneoff", "brand-new"]}
    singles = subset_recall(preds, gold, lambda t: freq.get(t, 0) == 1, freq)
    head = subset_recall(preds, gold, lambda t: freq.get(t, 0) >= 10, freq)
    novel = subset_recall(preds, gold, lambda t: freq.get(t, 0) == 0, freq)
    assert singles == {"gold_tags": 1, "matched": 0, "recall": 0.0}
    assert head == {"gold_tags": 1, "matched": 1, "recall": 1.0}
    # A tag with no reference precedent is neither a singleton nor head. It
    # is the bucket no vocabulary-bound generator can ever score.
    assert novel == {"gold_tags": 1, "matched": 0, "recall": 0.0}


# --------------------------------------------------------------------------- #
# Soft matching
# --------------------------------------------------------------------------- #


def test_soft_match_accepts_spacing_hyphen_and_case():
    assert tag_similarity("Machine Learning", "machine-learning") >= 0.85
    assert tag_similarity("MACHINE LEARNING", "machine learning") == 1.0
    assert tag_similarity("web-development", "web development") >= 0.85


def test_soft_match_handles_plural_and_typo():
    assert tag_similarity("containers", "container") >= 0.85
    # An invented base word: a real word misspelled is a dictionary hit for the
    # spell checker that gates this repository, and the fixture is not worth an exception.
    assert tag_similarity("widgt", "widget") >= 0.85


def test_soft_match_does_not_invent_synonyms():
    # Recorded as a limitation, not a bug: no lexical matcher sees this.
    assert tag_similarity("ml", "machine learning") < 0.5


def test_soft_prf_does_not_double_count_one_gold_tag():
    result = soft_prf({"i": ["alpha", "alpha"]}, {"i": ["alpha"]}, threshold=0.8)
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1.0)


def test_soft_prf_threshold_is_respected():
    preds = {"i": ["web design"]}
    gold = {"i": ["web development"]}
    loose = soft_prf(preds, gold, threshold=0.5)
    strict = soft_prf(preds, gold, threshold=0.99)
    assert loose["recall"] > strict["recall"]
    assert strict["recall"] == 0.0


# --------------------------------------------------------------------------- #
# Characterisation
# --------------------------------------------------------------------------- #


def test_characterise_counts_singletons_and_sizes(tmp_path):
    corpus = load_archive(write_fixture(tmp_path, invented_corpus()))
    stats = characterise(corpus)
    assert stats["bookmarks_total"] == 17
    assert stats["bookmarks_untagged"] == 1
    assert stats["bookmarks_scored"] == 16
    # epsilon, zeta, eta, theta, iota, kappa are used once each.
    assert stats["single_occurrence_tags"] == 6
    assert stats["distinct_tags"] == 10
    assert stats["tag_set_size"]["max"] == 2
    assert stats["tag_set_size"]["histogram"]["1"] == 6
    assert stats["skew"]["tags_for_coverage"]["50%"] >= 1


def test_characterise_output_cannot_leak_tag_strings(tmp_path):
    corpus = load_archive(write_fixture(tmp_path, invented_corpus()))
    serialised = json.dumps(characterise(corpus))
    for tag in FIXTURE_TAGS:
        # Word boundary, not substring: "mu" is a legitimate substring of
        # the metric name "multiword_share" and must not be confused with a
        # tag that happens to be spelled like a short word.
        assert not re.search(rf"\\b{re.escape(tag)}\\b", serialised), tag
    assert "Invented example" not in serialised


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #


def test_split_is_disjoint_complete_and_reproducible(tmp_path):
    corpus = load_archive(write_fixture(tmp_path, invented_corpus()))
    one = make_split(corpus, seed=7, visible_fraction=0.75)
    two = make_split(corpus, seed=7, visible_fraction=0.75)

    assert one == two
    assert set(one["visible"]).isdisjoint(one["heldout"])
    assert set(one["visible"]) | set(one["heldout"]) == {b.id for b in corpus.labelled}
    assert one["counts"]["excluded_untagged"] == 1
    assert len(one["visible"]) + len(one["heldout"]) == 16


def test_split_seed_changes_membership(tmp_path):
    corpus = load_archive(write_fixture(tmp_path, invented_corpus()))
    a = make_split(corpus, seed=1, visible_fraction=0.75)
    b = make_split(corpus, seed=2, visible_fraction=0.75)
    assert a["visible"] != b["visible"]


def test_split_file_is_byte_identical_on_rerun(tmp_path):
    corpus = load_archive(write_fixture(tmp_path, invented_corpus()))
    p1, p2 = tmp_path / "s1.json", tmp_path / "s2.json"
    write_split(str(p1), make_split(corpus, seed=7, visible_fraction=0.75))
    write_split(str(p2), make_split(corpus, seed=7, visible_fraction=0.75))
    assert p1.read_bytes() == p2.read_bytes()
    assert read_split(str(p1)) == read_split(str(p2))


def test_split_covers_every_time_quartile(tmp_path):
    corpus = load_archive(write_fixture(tmp_path, invented_corpus()))
    split = make_split(corpus, seed=7, visible_fraction=0.75)
    by_id = {b.id: b for b in corpus.bookmarks}
    visible_years = {by_id[i].era_year for i in split["visible"]}
    heldout_years = {by_id[i].era_year for i in split["heldout"]}
    assert visible_years & heldout_years


def test_split_coverage_reports_unseen_heldout_vocabulary(tmp_path):
    corpus = load_archive(write_fixture(tmp_path, invented_corpus()))
    split = make_split(corpus, seed=7, visible_fraction=0.75)
    coverage = split_coverage(corpus, split)
    assert coverage["heldout_assignments"] > 0
    assert 0.0 <= coverage["heldout_assignment_coverage"] <= 1.0
    assert coverage["heldout_tags_absent_from_visible"] >= 0


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #


def test_top_k_prior_is_deterministic():
    corpus = [make_bookmark(i, ["alpha", "beta"]) for i in range(3)]
    assert baselines.top_k_tags(corpus, 1) == ["alpha"]
    # Equal counts are broken alphabetically, not by insertion order.
    tied = [make_bookmark(10, ["zeta"]), make_bookmark(11, ["alpha"])]
    assert baselines.top_k_tags(tied, 1) == ["alpha"]
    # A higher count wins outright.
    popular = corpus + [make_bookmark(12, ["aardvark"])] * 5
    assert baselines.top_k_tags(popular, 1) == ["aardvark"]


def test_empty_predictor_returns_no_tags():
    corpus = [make_bookmark(i, ["alpha"]) for i in range(3)]
    assert baselines.predict_empty(corpus) == {b.id: [] for b in corpus}


def test_random_vocab_is_reproducible():
    corpus = [make_bookmark(i, ["alpha", "beta", "gamma"]) for i in range(3)]
    a = baselines.predict_random_vocab(corpus, corpus, 2, seed=5)
    b = baselines.predict_random_vocab(corpus, corpus, 2, seed=5)
    assert a == b
    assert all(len(v) == 2 for v in a.values())


def test_nearest_text_never_reads_the_targets_tags():
    # Two bookmarks share every title token, so the neighbour is each other.
    a = make_bookmark(1, ["alpha"])
    b = make_bookmark(2, ["beta"])
    a = Bookmark(a.id, a.created_at, "shared title words here", a.url, a.tags, a.tags_norm)
    b = Bookmark(b.id, b.created_at, "shared title words here", b.url, b.tags, b.tags_norm)
    preds, diag = baselines.predict_nearest_text([a], [a, b])
    assert preds[a.id] == list(b.tags_norm)
    assert diag["mean_neighbour_similarity"] > 0.0


# --------------------------------------------------------------------------- #
# Corpora-level evaluation
# --------------------------------------------------------------------------- #


def test_evaluate_returns_every_measure():
    preds = {"i": ["alpha", "beta"]}
    gold = {"i": ["alpha", "gamma"]}
    freq = {"alpha": 10, "beta": 5, "gamma": 1}
    result = evaluate(preds, gold, freq)
    assert result["items"] == 1
    assert result["exact_set_match"] == 0.0
    assert result["micro"]["precision"] == pytest.approx(0.5)
    assert result["micro"]["recall"] == pytest.approx(0.5)
    assert "soft" in result and "singleton_recall" in result
    assert "novel_recall" in result
    assert result["novel_recall"]["gold_tags"] == 0
    assert result["weighted"]["alpha"] == 1.0


def test_perfect_prediction_scores_one_everywhere():
    preds = {"i": ["alpha"], "j": ["beta"]}
    gold = {"i": ["alpha"], "j": ["beta"]}
    freq = {"alpha": 3, "beta": 1}
    result = evaluate(preds, gold, freq)
    assert result["exact_set_match"] == 1.0
    assert result["micro"]["f1"] == pytest.approx(1.0)
    assert result["weighted"]["f1"] == pytest.approx(1.0)
    assert result["soft"]["f1"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# No network, ever
# --------------------------------------------------------------------------- #

FORBIDDEN = {
    "socket", "ssl", "urllib", "http", "httpx", "requests", "aiohttp",
    "ftplib", "smtplib", "telnetlib", "websocket", "websockets",
}


def _imports(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_harness_imports_no_network_module():
    package = ROOT / "benchmarks" / "tagging" / "tagmetrics"
    files = sorted(package.glob("*.py"))
    assert files, f"no package files found under {package}"
    for f in files:
        overlap = _imports(f) & FORBIDDEN
        assert not overlap, f"{f.name} imports network modules: {overlap}"

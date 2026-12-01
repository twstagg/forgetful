"""Scoring measures for a generated tag set against hand-authored tags.

Every measure here answers a different question and every one can be gamed
by a different degenerate strategy. The rule for using them together:

  - exact set match is the headline only when tag sets are small and the
    label vocabulary is stable. Neither is true here.
  - micro precision/recall/F1 is the honest general-purpose number.
  - frequency-weighted F1 says whether the generator captured the tags that
    carry corpus coverage. It is also a popularity prior in metric form.
  - soft match separates "wrong" from "spelled differently". It is not a
    synonym detector.
  - singleton recall is the long-tail diagnostic. It is where a real
    generator has to earn its keep on this corpus.

Conventions, fixed once so runs are comparable:

  - Comparison is on the normalised form (casefold, NFKC, whitespace).
  - A prediction equal to a gold tag is a hit regardless of position. Tag
    lists are sets; order carries no information.
  - If a prediction is empty, precision for that item is 0.0, not 1.0.
    Treating silence as perfect precision is how a do-nothing generator
    tops a precision table.
  - Gold sets are expected non-empty. The corpus layer excludes untagged
    bookmarks from scored populations for this reason. The functions still
    define behaviour for empty gold so they can be unit tested.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from .corpus import normalise_tag, tokens


@dataclass(frozen=True)
class Score:
    precision: float
    recall: float
    f1: float

    def as_dict(self) -> dict[str, float]:
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


def _f1(p: float, r: float) -> float:
    return (2 * p * r / (p + r)) if (p + r) else 0.0


def _prepared(pred: Sequence[str]) -> list[str]:
    out = []
    for t in pred:
        n = normalise_tag(t)
        if n:
            out.append(n)
    # Sets, not lists. A generator that repeats a tag does not get credit
    # for it twice, and duplicate predictions are not a way to raise recall.
    return list(dict.fromkeys(out))


def exact_set_match(pred: Sequence[str], gold: Sequence[str]) -> bool:
    """1.0 only when the two tag sets are identical, 0.0 otherwise.

    Good for: a hard, unambiguous, unweighted statement of correctness that
    nobody can argue with, and a fair comparison across corpora.

    Happily gets wrong: a 4-of-5 result scores the same as 0-of-5. With five
    tags per bookmark the chance of an exact match by a genuinely good
    generator is still small, so a table of zeros tells you almost nothing.
    It also cannot distinguish a near miss from noise, and it gives a free
    win on any empty-gold item, which is why those are excluded upstream.
    """
    return set(_prepared(pred)) == set(_prepared(gold))


def prf(pred: Sequence[str], gold: Sequence[str]) -> Score:
    """Unweighted per-item precision, recall and F1.

    Good for: the default honest summary. Precision punishes speculative
    tags, recall punishes timidity, F1 balances them.

    Happily gets wrong: it prices a tag used once exactly as high as the
    most common tag in the corpus, so a generator that nails the long tail
    and misses the head looks identical to the reverse. It also treats every
    spelling of a tag as simply wrong, which is why soft match exists.
    """
    p_tags, g_tags = set(_prepared(pred)), set(_prepared(gold))
    if not p_tags and not g_tags:
        return Score(1.0, 1.0, 1.0)
    tp = len(p_tags & g_tags)
    precision = tp / len(p_tags) if p_tags else 0.0
    recall = tp / len(g_tags) if g_tags else 0.0
    return Score(precision, recall, _f1(precision, recall))


def micro_prf(
    predictions: Mapping[str, Sequence[str]],
    gold: Mapping[str, Sequence[str]],
) -> Score:
    """Pool every hit, miss and false positive, then divide once.

    Good for: the corpus-level score that does not let a few bookmarks with
    many tags dominate. This is the number to quote.

    Happily gets wrong: a handful of easy bookmarks can lift it, and it is
    not comparable across corpora with different average tag-set sizes.
    """
    tp = fp = fn = 0
    for key, g in gold.items():
        p_tags, g_tags = set(_prepared(predictions.get(key, []))), set(_prepared(g))
        tp += len(p_tags & g_tags)
        fp += len(p_tags - g_tags)
        fn += len(g_tags - p_tags)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return Score(precision, recall, _f1(precision, recall))


def macro_prf(
    predictions: Mapping[str, Sequence[str]],
    gold: Mapping[str, Sequence[str]],
) -> Score:
    """Average the per-item score, each bookmark weighted equally.

    Good for: showing whether quality is uniform. A large gap between macro
    and micro means the result depends on a few bookmarks.

    Happily gets wrong: one catastrophic bookmark can move it as much as one
    perfect one, and with a fixed tag count per bookmark it is mostly a
    noisier version of micro.
    """
    if not gold:
        return Score(0.0, 0.0, 0.0)
    scores = [prf(predictions.get(k, []), g) for k, g in gold.items()]
    n = len(scores)
    return Score(
        sum(s.precision for s in scores) / n,
        sum(s.recall for s in scores) / n,
        sum(s.f1 for s in scores) / n,
    )


def make_weight(
    frequencies: Mapping[str, int],
    alpha: float = 1.0,
) -> Callable[[str], float]:
    """Weight a tag by how often the reference corpus uses it.

    weight(t) = (count(t) + 1) ** alpha

    The +1 is deliberate. Without it a tag that never appears in the
    reference set would weigh nothing, and a generator could skip every
    novel label for free. With it, an unseen tag still costs something, just
    far less than a common one.

    alpha = 1.0 is "coverage weighting": matching a tag used 100 times is
    worth about 50 times matching a singleton. Lower alpha flattens the
    prior, 0.0 recovers unweighted PRF.
    """
    if alpha < 0:
        raise ValueError("alpha must be non-negative")

    def weight(tag: str) -> float:
        return float(frequencies.get(normalise_tag(tag), 0) + 1) ** alpha

    return weight


def weighted_prf(
    predictions: Mapping[str, Sequence[str]],
    gold: Mapping[str, Sequence[str]],
    weight: Callable[[str], float],
) -> Score:
    """Precision and recall where each tag contributes its corpus weight.

    Good for: answering "did the generator find the tags that matter for
    organising this corpus", where mattering is defined by re-use. It is the
    measure that reflects the difference between a stable taxonomy and a
    pile of one-offs.

    Happily gets wrong: this is a popularity prior expressed as a metric. A
    generator that outputs the head of the frequency distribution and
    nothing else will beat a careful generator that captures the
    idiosyncratic tags, and that is not a defect of the generator. It also
    makes scores incomparable across corpora, and it rewards memorising the
    label vocabulary over reading the bookmark.

    Use it next to singleton_recall, never instead of it.
    """
    wp = wg = hit = 0.0
    for key, g in gold.items():
        p_tags, g_tags = set(_prepared(predictions.get(key, []))), set(_prepared(g))
        matched = p_tags & g_tags
        wp += sum(weight(t) for t in p_tags)
        wg += sum(weight(t) for t in g_tags)
        hit += sum(weight(t) for t in matched)
    precision = hit / wp if wp else 0.0
    recall = hit / wg if wg else 0.0
    return Score(precision, recall, _f1(precision, recall))


def subset_recall(
    predictions: Mapping[str, Sequence[str]],
    gold: Mapping[str, Sequence[str]],
    selector: Callable[[str], bool],
    frequencies: Mapping[str, int],
) -> dict:
    """Recall restricted to gold tags that satisfy a selector.

    Used for the two diagnostics that the aggregate numbers hide:

      singleton recall: tags used exactly once in the reference corpus.
      head recall: tags used at least ten times.

    Good for: locating where a score comes from. A high head recall with a
    near-zero singleton recall is a frequency prior wearing a model's coat.

    Happily gets wrong: it is a recall fragment, with no precision
    counterpart. A generator that emits every tag in the vocabulary would
    score 1.0 here. It is a diagnostic and must not be reported as a
    headline score.
    """
    want = hit = 0
    for key, g in gold.items():
        p_tags = set(_prepared(predictions.get(key, [])))
        for t in set(_prepared(g)):
            if selector(t):
                want += 1
                if t in p_tags:
                    hit += 1
    return {
        "gold_tags": want,
        "matched": hit,
        "recall": hit / want if want else 0.0,
    }


def stem(token: str) -> str:
    """Very small, English-biased suffix stripper for word-form matching.

    Handles the forms that actually differ between a tag and its plural or
    verb form: -ies, -es, -s, -ing, -ed. It is not a stemmer in any serious
    sense and it will mangle short words and non-English tokens. That is an
    accepted cost: the soft matcher uses it only as one of several signals,
    and a false stem match is visible in the soft score moving away from the
    exact score.
    """
    t = token
    if len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("ing") and len(t) > 5:
        return t[:-3]
    if t.endswith("ed") and len(t) > 4:
        return t[:-2]
    if t.endswith("es") and len(t) > 4:
        return t[:-2]
    if t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def tag_similarity(a: str, b: str) -> float:
    """Similarity in [0, 1] between two tags, tolerant of form, not meaning.

    Signals, in the order they are trusted:
      1. normalised equality -> 1.0
      2. equal stemmed token multisets -> 0.97 (plural, verb form)
      3. token-set Jaccard (word order, extra joining words)
      4. character-sequence ratio (typos, hyphens, spacing)

    Good for: catching "Machine Learning" vs "machine-learning",
    "color" vs "colour", "runs" vs "run".

    Happily gets wrong: it cannot see synonyms. "ml" and "machine learning"
    score near zero, as do "js" and "javascript". It also gives partial
    credit to tags that merely share a common word ("web development" vs
    "web design" score about 0.7), which is why the threshold matters and
    why the soft score is reported separately rather than replacing the
    strict one.
    """
    na, nb = normalise_tag(a), normalise_tag(b)
    if na == nb:
        return 1.0

    ta, tb = tokens(na), tokens(nb)
    if ta and tb and [stem(t) for t in ta] == [stem(t) for t in tb]:
        return 0.97
    if ta and tb:
        sa, sb = set(ta), set(tb)
        jaccard = len(sa & sb) / len(sa | sb)
    else:
        # A tag with no ASCII word tokens can still be compared as a string,
        # but there is no token evidence to add.
        jaccard = 0.0

    ratio = SequenceMatcher(None, na, nb).ratio()
    return max(jaccard, ratio)


def _greedy_match(
    pred: Sequence[str],
    gold: Sequence[str],
    similarity: Callable[[str], float],
    threshold: float,
) -> list[float]:
    """Deterministic best-first bipartite matching above a threshold.

    Greedy, not optimal. For sets of five that is plenty; an optimal
    assignment would only differ when several candidates straddle the
    threshold, and the difference is documented rather than hidden.
    """
    candidates = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            s = similarity(p, g)
            if s >= threshold:
                candidates.append((s, i, j))
    candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
    used_p: set[int] = set()
    used_g: set[int] = set()
    matches: list[float] = []
    for s, i, j in candidates:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        matches.append(s)
    return matches


def soft_prf(
    predictions: Mapping[str, Sequence[str]],
    gold: Mapping[str, Sequence[str]],
    threshold: float = 0.85,
    similarity: Callable[[str, str], float] = tag_similarity,
) -> dict:
    """PRF where a predicted tag counts if it is close enough to a gold tag.

    Returns pooled precision, recall, F1 and the mean best-match similarity
    in both directions.

    Good for: separating a generator that understood the bookmark from one
    that understood it but spelled the label differently. Compare against
    strict micro F1: the gap is the cost of spelling, not of judgement.

    Happily gets wrong: the threshold is a judgement call. At 0.85 a shared
    word can carry a false match; at 0.95 genuine typos slip through. The
    mean-similarity figures are worst-case gameable, because a generator
    that emits many tags can always find one near-neighbour per prediction.
    Never compare mean similarity across generators that emit different
    numbers of tags.
    """
    tp = fp = fn = 0
    best_pred: list[float] = []
    best_gold: list[float] = []
    for key, g in gold.items():
        p_tags = _prepared(predictions.get(key, []))
        g_tags = _prepared(g)
        matches = _greedy_match(p_tags, g_tags, similarity, threshold)
        tp += len(matches)
        fp += len(p_tags) - len(matches)
        fn += len(g_tags) - len(matches)
        for p in p_tags:
            best_pred.append(max((similarity(p, gg) for gg in g_tags), default=0.0))
        for gg in g_tags:
            best_gold.append(max((similarity(p, gg) for p in p_tags), default=0.0))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
        "mean_best_similarity_pred_to_gold": (
            sum(best_pred) / len(best_pred) if best_pred else 0.0
        ),
        "mean_best_similarity_gold_to_pred": (
            sum(best_gold) / len(best_gold) if best_gold else 0.0
        ),
    }


def evaluate(
    predictions: Mapping[str, Sequence[str]],
    gold: Mapping[str, Sequence[str]],
    reference_frequencies: Mapping[str, int],
    alpha: float = 1.0,
    soft_threshold: float = 0.85,
) -> dict:
    """Run every measure over one prediction set.

    `gold` defines the scored population. `reference_frequencies` must be
    built from data the generator was allowed to see, never from the scored
    set, or the weighted measure silently leaks the answer distribution.

    The three recall buckets partition the gold tags by how much precedent
    the reference set gives them:

      head_recall       used at least ten times, the stable taxonomy
      singleton_recall  used exactly once, the visible long tail
      novel_recall      never used at all, the truly unseen labels

    The last one cannot be scored by any generator restricted to the
    reference vocabulary, so it is the one that separates a model from a
    lookup table.
    """
    weight = make_weight(reference_frequencies, alpha)
    micro = micro_prf(predictions, gold)
    return {
        "items": len(gold),
        "exact_set_match": (
            sum(1 for k, g in gold.items() if exact_set_match(predictions.get(k, []), g))
            / len(gold)
            if gold else 0.0
        ),
        "micro": micro.as_dict(),
        "macro": macro_prf(predictions, gold).as_dict(),
        "weighted": {
            **weighted_prf(predictions, gold, weight).as_dict(),
            "alpha": alpha,
        },
        "soft": soft_prf(predictions, gold, threshold=soft_threshold),
        "singleton_recall": subset_recall(
            predictions, gold, lambda t: reference_frequencies.get(t, 0) == 1,
            reference_frequencies,
        ),
        "novel_recall": subset_recall(
            predictions, gold, lambda t: reference_frequencies.get(t, 0) == 0,
            reference_frequencies,
        ),
        "head_recall": subset_recall(
            predictions, gold, lambda t: reference_frequencies.get(t, 0) >= 10,
            reference_frequencies,
        ),
    }

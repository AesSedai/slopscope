"""Review evidence from audited replies. These groupings have no effect on the bank."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import pairwise
from math import log, sqrt

from slopscope.attribution import WORD


def _terms(text):
    words = WORD.findall(text.lower())
    return set(words) | {a + " " + b for a, b in pairwise(words)}


def _distinct(ranked, metas, limit, *, groups=None, texts=None):
    groups = set() if groups is None else groups
    texts = set() if texts is None else texts
    chosen = []
    for i in ranked:
        group, text = metas[i]["group"], metas[i]["text"]
        if group in groups or text in texts:
            continue
        groups.add(group)
        texts.add(text)
        chosen.append(i)
        if len(chosen) == limit:
            break
    return chosen


def _examples(rows, metas, terms, background):
    """Find wording common to this feature across groups but rare in the overall probe."""
    frequency = Counter()
    by_group = defaultdict(set)
    groups = {metas[i]["group"] for i in rows}
    for i in rows:
        frequency.update(terms[i])
        for term in terms[i]:
            by_group[term].add(metas[i]["group"])
    weights = {}
    for term, count in frequency.items():
        share = count / len(rows)
        lift = share * len(metas) / background[term]
        support = len(by_group[term])
        if support >= 5 and share >= 0.05 and lift >= 3:
            weights[term] = log(lift) * sqrt(share * support / len(groups))
    clues = {}
    for term in sorted(weights, key=lambda t: (-weights[t], t)):
        if not any(term in t.split() or t in term.split() for t in clues):
            clues[term] = weights[term]
            if len(clues) == 6:
                break

    # Rows are already ordered by strength. Counterexamples come from the far end of the clue ranking, in groups and
    # text apart from the two most typical hits, so they stay independent of the common case.
    ranked = sorted(rows, key=lambda i: -sum(w for t, w in clues.items() if t in terms[i]))
    seen, texts = set(), set()
    _distinct(ranked, metas, 2, groups=seen, texts=texts)
    counter = _distinct(reversed(ranked), metas, 2, groups=seen, texts=texts)
    return {"rows": rows, "counterexamples": counter}


# Two features that each fire on a large share of all sentences share many of them by chance alone. A pair must share
# at least MIN_LIFT times what two independent features of the same sizes would. On the Gemma 4 run, 2 of 179 pairs
# fell below 3x, both between features firing on 20-27% of unseen sentences; every other pair was 14x or more.
MIN_LIFT = 5


def _pairs(profiles, sentences, by_latent, metas):
    # Compare strength above the audit's mid band, limiting the effect of outliers.
    soft = {k: {i: min(3, z - 0.5) for i, z in p.items()} for k, p in profiles.items()}
    norms = {k: sqrt(sum(x * x for x in p.values())) for k, p in soft.items()}
    pairs = []
    for a, item in by_latent.items():
        left = set(item["rows"])
        counts = Counter(b for i in left for b in sentences[i]["hits"] if a < b)
        for b, count in counts.items():
            if count < 4:
                continue
            right = set(by_latent[b]["rows"])
            if count < MIN_LIFT * len(left) * len(right) / len(metas):
                continue
            coverage = count / max(len(left), len(right))
            dot = sum(soft[a][i] * soft[b][i] for i in soft[a].keys() & soft[b].keys())
            cosine = dot / (norms[a] * norms[b])
            if coverage < 0.2 and cosine < 0.3:
                continue

            contrast = {i: soft[a].get(i, 0) / norms[a] - soft[b].get(i, 0) / norms[b] for i in left ^ right}

            shared = left & right
            compared = overlap = 0
            for i in shared:
                hits = sentences[i]["hits"]
                x, y = hits[a].get("highlight"), hits[b].get("highlight")
                if x and y:
                    compared += 1
                    overlap += max(x["token_start"], y["token_start"]) < min(x["token_end"], y["token_end"])
            pairs.append(
                {
                    "a": a,
                    "b": b,
                    "shared_hits": count,
                    "a_only_hits": len(left) - count,
                    "b_only_hits": len(right) - count,
                    "coverage_a": count / len(left),
                    "coverage_b": count / len(right),
                    "similarity": cosine,
                    "compared_spans": compared,
                    "overlapping_spans": overlap,
                    "shared": _distinct(
                        sorted(shared, key=lambda i: (-min(profiles[a][i], profiles[b][i]), i)), metas, 4
                    ),
                    "a_only": _distinct(sorted(left - right, key=lambda i: (-contrast[i], i)), metas, 4),
                    "b_only": _distinct(sorted(right - left, key=lambda i: (contrast[i], i)), metas, 4),
                }
            )
    return sorted(
        pairs, key=lambda p: (-min(p["coverage_a"], p["coverage_b"]), -p["shared_hits"], p["a"], p["b"])
    )


def _groups(keys, pairs):
    """Batches of related features for review: every feature linked by a pair, directly or through others.

    Batches come in the order of their first member in `keys`, and members keep `keys` order, so concatenating the
    batches gives the review order. A feature with no pair is a batch of one.
    """
    parent = {k: k for k in keys}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for p in pairs:
        parent[root(p["a"])] = root(p["b"])
    groups: dict[str, list[str]] = {}
    for k in keys:
        groups.setdefault(root(k), []).append(k)
    return list(groups.values())


def build_evidence(metas, profiles, highlight=None):
    """Profiles hold sparse z >= 0.5 scores. Only z >= 1 counts as a hit."""
    terms = [_terms(m["text"]) for m in metas]
    background = Counter(t for ts in terms for t in ts)
    sentences = {}
    by_latent = {}
    for key, z in profiles.items():
        rows = sorted((i for i in z if z[i] >= 1), key=lambda i: (-z[i], i))
        by_latent[key] = _examples(rows, metas, terms, background)
        for i in rows:
            if i not in sentences:
                sentences[i] = {
                    k: metas[i].get(k) for k in ("text", "group", "job_id", "turn_idx", "sent_idx")
                }
                sentences[i]["hits"] = {}
            sentences[i]["hits"][key] = {"z": round(z[i], 4)}

    if highlight is not None:
        highlight(sentences, metas)
    pairs = _pairs(profiles, sentences, by_latent, metas)
    return {
        "by_latent": by_latent,
        "sentences": sentences,
        "groups": _groups(by_latent, pairs),
        "pairs": pairs,
        "n_highlights": sum("highlight" in hit for s in sentences.values() for hit in s["hits"].values()),
    }

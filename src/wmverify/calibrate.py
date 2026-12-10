"""Empirical false-positive-rate calibration on benign (unwatermarked) text.

vLLM's documentation asks deployers to "measure the false-positive rate on
representative unwatermarked traffic with the deployed key"; this module does
that for every keyring entry and for the family-wise decision across entries.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .stats import Correction, adjust_log_pvalues
from .verifier import Verifier

ALPHAS = (0.1, 0.05, 0.01, 0.001)


def read_corpus(paths: Iterable[str | Path]) -> list[str]:
    """Read documents: ``.jsonl`` (one ``{"text": ...}`` per line) or any other file as one document."""
    docs: list[str] = []
    for raw in paths:
        path = Path(raw)
        if path.suffix == ".jsonl":
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    docs.append(str(json.loads(line)["text"]))
        else:
            docs.append(path.read_text(encoding="utf-8"))
    return docs


def chunk_words(docs: Sequence[str], words: int | None) -> list[str]:
    """Split documents into consecutive windows of ``words`` whitespace-separated words."""
    if not words:
        return [d for d in docs if d.strip()]
    chunks = []
    for doc in docs:
        parts = doc.split()
        for start in range(0, len(parts) - words + 1, words):
            chunks.append(" ".join(parts[start : start + words]))
    return chunks


def wilson_upper(k: int, n: int, z: float = 1.959963984540054) -> float:
    """Upper bound of the Wilson score interval (95 % by default)."""
    if n == 0:
        return 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (centre + margin) / denom)


def ks_uniform(p_values: Sequence[float]) -> float:
    """Kolmogorov-Smirnov distance between the p-values and Uniform(0, 1)."""
    xs = sorted(p_values)
    n = len(xs)
    if n == 0:
        return 0.0
    return max(max((i + 1) / n - x, x - i / n) for i, x in enumerate(xs))


def _rates(p_values: Sequence[float]) -> dict[str, Any]:
    n = len(p_values)
    out = {}
    for a in ALPHAS:
        k = sum(1 for p in p_values if p <= a)
        out[str(a)] = {"flagged": k, "fpr": k / n if n else 0.0, "wilson_upper95": wilson_upper(k, n)}
    return out


def calibrate(
    verifier: Verifier,
    documents: Sequence[str],
    corpus_name: str = "",
    correction: Correction = "holm",
    min_tokens: int = 0,
) -> dict[str, Any]:
    """Run every candidate on every document; return a ``wmverify-calibration/1`` dict."""
    entries = verifier.candidates()
    per_key: dict[str, list[float]] = {e.id: [] for e in entries}
    tokens: dict[str, list[int]] = {e.id: [] for e in entries}
    repeated: dict[str, int] = {e.id: 0 for e in entries}
    family: list[float] = []
    used = 0
    for doc in documents:
        report = verifier.verify(text=doc, alpha=0.5, correction=correction, min_tokens=0)
        tested = [o for o in report.outcomes if o.result is not None]
        if not tested or min(o.result.num_scored_tokens for o in tested) < max(min_tokens, 1):  # type: ignore[union-attr]
            continue
        used += 1
        for o in tested:
            assert o.result is not None
            per_key[o.entry.id].append(o.result.p_value)
            tokens[o.entry.id].append(o.result.num_scored_tokens)
            repeated[o.entry.id] += o.result.repeated_contexts
        adj = adjust_log_pvalues([o.result.log_p_value for o in tested], correction)  # type: ignore[union-attr]
        family.append(math.exp(min(adj)))
    digest = hashlib.sha256("\x1e".join(documents).encode("utf-8")).hexdigest()
    keys = {}
    for entry in entries:
        ps = per_key[entry.id]
        keys[entry.id] = {
            "scheme": entry.scheme,
            "tokenizer": entry.tokenizer,
            "documents": len(ps),
            "mean_scored_tokens": (sum(tokens[entry.id]) / len(ps)) if ps else 0.0,
            "repeated_contexts_total": repeated[entry.id],
            "rates": _rates(ps),
            "ks_distance_from_uniform": ks_uniform(ps),
        }
    return {
        "format": "wmverify-calibration/1",
        "created": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat(),
        "wmverify_version": __version__,
        "corpus": {"name": corpus_name, "documents": used, "sha256": digest},
        "multiple_testing_correction": correction,
        "keys": keys,
        "family": {"documents": len(family), "rates": _rates(family)},
    }

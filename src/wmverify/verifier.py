"""Test text against every candidate configuration and report the evidence basis."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from . import __version__
from .keyring import KeyEntry, Keyring
from .schemes import SCHEMES, DetectionResult, Detector
from .stats import Correction, adjust_log_pvalues
from .tokenization import TokenizerRegistry

Tier = Literal["public", "expert"]

# Code of Practice on Transparency of AI-Generated Content (final, 2026):
# "very short text" is understood as text shorter than 200 tokens.
DEFAULT_MIN_TOKENS = 200

METHOD = (
    "Statistical test for an engine-native text watermark (Gumbel-max token "
    "selection keyed by a secret). The p-value is the probability of a score at "
    "least this high if the text was NOT generated with the tested key, under "
    "the assumption that scored contexts are independent."
)

LIMITATIONS = [
    "A positive result means the token sequence carries the keyed signal; it is "
    "not proof of who produced or published the text.",
    "A negative result does not show that the text is human-written: other "
    "models, unwatermarked requests (e.g. greedy decoding), paraphrasing, "
    "translation or heavy editing all remove or weaken the signal.",
    "Detection only covers the keys, schemes and tokenizers in this service's keyring.",
]


@dataclass
class CandidateOutcome:
    entry: KeyEntry
    result: DetectionResult | None
    error: str | None = None
    adjusted_log_p: float = 0.0


@dataclass
class Report:
    verdict: str
    alpha: float
    correction: str
    min_tokens: int
    outcomes: list[CandidateOutcome]
    best: CandidateOutcome | None
    calibration: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self, tier: Tier = "expert") -> dict[str, Any]:
        out: dict[str, Any] = {
            "verdict": self.verdict,
            "evidence_basis": "watermark",
            "method": METHOD,
            "candidates_tested": len(self.outcomes),
            "significance_level": self.alpha,
            "multiple_testing_correction": self.correction,
            "limitations": LIMITATIONS,
            "notes": self.notes,
            "wmverify_version": __version__,
        }
        best = self.best
        if best is not None and best.result is not None and self.verdict == "watermark_detected":
            info = SCHEMES[best.entry.scheme]
            out["match"] = {"engine": info.engine, "scheme": best.entry.scheme}
            if tier == "expert":
                out["match"].update(_expert_view(best))
        if tier == "expert":
            out["candidates"] = [_expert_view(o) for o in self.outcomes]
            out["calibration"] = self.calibration
        return out


def _expert_view(outcome: CandidateOutcome) -> dict[str, Any]:
    view: dict[str, Any] = {"key": outcome.entry.public_view()}
    if outcome.error is not None:
        view["error"] = outcome.error
        return view
    r = outcome.result
    assert r is not None
    view.update(
        {
            "num_scored_tokens": r.num_scored_tokens,
            "tokens_examined": r.tokens_examined,
            "repeated_contexts": r.repeated_contexts,
            "score": r.score,
            "z_score": r.z_score,
            "p_value": r.p_value,
            "log10_p_value": r.log_p_value / math.log(10),
            "adjusted_p_value": math.exp(outcome.adjusted_log_p),
            "log10_adjusted_p_value": outcome.adjusted_log_p / math.log(10),
        }
    )
    if r.details:
        view["details"] = r.details
    return view


class Verifier:
    def __init__(
        self,
        keyring: Keyring,
        tokenizers: TokenizerRegistry | None = None,
        calibration: dict[str, Any] | None = None,
        include_retired: bool = True,
    ):
        self.keyring = keyring
        self.tokenizers = tokenizers or TokenizerRegistry(keyring.tokenizers, keyring.base_dir)
        self.calibration = calibration
        self.include_retired = include_retired
        self._detectors: dict[str, Detector] = {}

    def detector(self, entry: KeyEntry) -> Detector:
        if entry.id not in self._detectors:
            self._detectors[entry.id] = self.keyring.detector(entry)
        return self._detectors[entry.id]

    def candidates(self, tokenizer: str | None = None) -> list[KeyEntry]:
        entries = self.keyring.candidates(self.include_retired)
        if tokenizer is not None:
            entries = [e for e in entries if e.tokenizer == tokenizer]
        return entries

    def verify(
        self,
        text: str | None = None,
        token_ids: Sequence[int] | None = None,
        tokenizer: str | None = None,
        prompt_token_ids: Sequence[int] = (),
        alpha: float = 0.01,
        correction: Correction = "holm",
        min_tokens: int = DEFAULT_MIN_TOKENS,
    ) -> Report:
        if (text is None) == (token_ids is None):
            raise ValueError("pass exactly one of text or token_ids")
        if token_ids is not None and tokenizer is None:
            raise ValueError("token_ids need the tokenizer name they were produced with")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        entries = self.candidates(tokenizer)
        encoded: dict[str, list[int]] = {}
        outcomes: list[CandidateOutcome] = []
        for entry in entries:
            try:
                if token_ids is not None:
                    ids = list(token_ids)
                else:
                    if entry.tokenizer not in encoded:
                        encoded[entry.tokenizer] = self.tokenizers.encode(entry.tokenizer, text or "")
                    ids = encoded[entry.tokenizer]
                result = self.detector(entry).detect(ids, prompt_token_ids)
                outcomes.append(CandidateOutcome(entry, result))
            except Exception as error:  # report per-candidate failures, keep testing others
                outcomes.append(CandidateOutcome(entry, None, f"{type(error).__name__}: {error}"))
        tested = [o for o in outcomes if o.result is not None]
        adjusted = adjust_log_pvalues([o.result.log_p_value for o in tested], correction)  # type: ignore[union-attr]
        for outcome, adj in zip(tested, adjusted, strict=True):
            outcome.adjusted_log_p = adj
        best = min(tested, key=lambda o: o.adjusted_log_p, default=None)
        notes: list[str] = []
        if not tested:
            verdict = "error" if outcomes else "no_candidates"
        elif best is not None and best.adjusted_log_p <= math.log(alpha):
            verdict = "watermark_detected"
        elif max(o.result.num_scored_tokens for o in tested) < min_tokens:  # type: ignore[union-attr]
            verdict = "inconclusive"
            notes.append(f"Fewer than {min_tokens} scored tokens; too short to rule out a watermark.")
        else:
            verdict = "no_watermark_detected"
        calibration = None
        if self.calibration is not None and best is not None:
            calibration = self.calibration.get("keys", {}).get(best.entry.id)
            if calibration is not None:
                calibration = {
                    "key_id": best.entry.id,
                    "corpus": self.calibration.get("corpus"),
                    "created": self.calibration.get("created"),
                    **calibration,
                }
        return Report(verdict, alpha, correction, min_tokens, outcomes, best, calibration, notes)


def load_calibration(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != "wmverify-calibration/1":
        raise ValueError("not a wmverify calibration file")
    return dict(data)

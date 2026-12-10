"""Real-world check: empirical FPR on benign human text with real tokenizers,
plus synthetic positive controls and throughput.

Inputs (downloaded into realworld/data/, not committed):
  Project Gutenberg plain texts 1342, 2701, 84 (English), 2229 (German),
  the EU Code of Practice on Transparency of AI-Generated Content (PDF text),
  CPython 3.13.0 Lib/argparse.py (source code, highly repetitive),
  tokenizer.json of Qwen/Qwen3-0.6B and openai-community/gpt2.

Run:  python realworld/run.py  > realworld/results.json
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from wmverify.calibrate import calibrate, chunk_words
from wmverify.keyring import KeyEntry, Keyring, KeySource
from wmverify.simulate import generate_sglang_gumbel, generate_vllm_gumbel, random_logits
from wmverify.verifier import Verifier

DATA = Path(__file__).parent / "data"
SOURCES = {
    "gutenberg-en": ["gutenberg-1342.txt", "gutenberg-2701.txt", "gutenberg-84.txt"],
    "gutenberg-de": ["gutenberg-2229.txt"],
    "eu-code-of-practice": ["eu-code-of-practice.txt"],
    "python-source": ["cpython-argparse.py.txt"],
}
CHUNK_WORDS = 300

VLLM_KEY = "15726070495360670683"
VLLM_KEY_2 = "42"
SGLANG_KEY = "0123456789abcdef"
SGLANG_KEY_B = "fedcba9876543210"


def build_ring(extra_nodedup: bool = False) -> Keyring:
    ring = Keyring(
        tokenizers={"qwen3": {"file": "qwen3-tokenizer.json"}, "gpt2": {"file": "gpt2-tokenizer.json"}},
        path=DATA / "keyring.json",
    )
    v, s = "vllm/gumbel/philox4x32-10-v1", "sglang/gumbel/murmur3-x86_32-v1"
    ring.add(KeyEntry("q-vllm-cw4", v, KeySource(key=VLLM_KEY), "qwen3", {"context_width": 4}))
    ring.add(KeyEntry("q-vllm-cw1", v, KeySource(key=VLLM_KEY_2), "qwen3", {"context_width": 1}))
    ring.add(
        KeyEntry(
            "q-vllm-dual",
            "vllm/dual_key_gumbel/philox4x32-10-v1",
            KeySource(key=VLLM_KEY),
            "qwen3",
            {"alpha": 0.1},
        )
    )
    ring.add(KeyEntry("q-sglang", s, KeySource(key=SGLANG_KEY), "qwen3"))
    ring.add(
        KeyEntry("g-sglang-dual", s, KeySource(key=SGLANG_KEY), "gpt2", source_b=KeySource(key=SGLANG_KEY_B))
    )
    ring.add(KeyEntry("g-vllm-cw4", v, KeySource(key=VLLM_KEY), "gpt2", {"context_width": 4}))
    if extra_nodedup:
        ring.add(
            KeyEntry(
                "q-vllm-cw1-nodedup",
                v,
                KeySource(key=VLLM_KEY_2),
                "qwen3",
                {"context_width": 1, "deduplicate_contexts": False},
            )
        )
    return ring


def summarise(cal: dict) -> dict:
    out = {"documents": cal["corpus"]["documents"], "keys": {}}
    for kid, k in cal["keys"].items():
        r = k["rates"]
        out["keys"][kid] = {
            "fpr@0.05": r["0.05"]["fpr"],
            "fpr@0.01": r["0.01"]["fpr"],
            "flagged@0.01": r["0.01"]["flagged"],
            "wilson95@0.01": round(r["0.01"]["wilson_upper95"], 4),
            "mean_scored_tokens": round(k["mean_scored_tokens"], 1),
            "ks": round(k["ks_distance_from_uniform"], 3),
        }
    f = cal["family"]["rates"]
    out["family_holm"] = {"fpr@0.01": f["0.01"]["fpr"], "flagged@0.01": f["0.01"]["flagged"]}
    return out


def fpr_section() -> dict:
    results = {}
    ring = build_ring()
    ablation = build_ring(extra_nodedup=True)
    for name, files in SOURCES.items():
        docs = [(DATA / f).read_text(encoding="utf-8") for f in files]
        chunks = chunk_words(docs, CHUNK_WORDS)
        results[name] = summarise(calibrate(Verifier(ring), chunks, corpus_name=name))
        abl = calibrate(Verifier(ablation), chunks, corpus_name=name)["keys"]["q-vllm-cw1-nodedup"]
        results[name]["ablation_cw1_no_dedup_fpr@0.01"] = abl["rates"]["0.01"]["fpr"]
    return results


def entropy(logits_scale: float, vocab: int, rng: np.random.Generator) -> float:
    ents = []
    for _ in range(200):
        z = rng.normal(size=vocab) * logits_scale
        p = np.exp(z - z.max())
        p /= p.sum()
        ents.append(float(-(p * np.log(p)).sum()))
    return float(np.mean(ents))


def positive_section(
    scales: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0), targets: tuple[str, ...] = ("q-vllm-cw4", "q-sglang")
) -> dict:
    ring = build_ring()
    verifier = Verifier(ring)
    vocab, n_tokens, n_seq = 4096, 200, 30
    out = {"vocab": vocab, "tokens": n_tokens, "sequences_per_cell": n_seq, "cells": []}
    rng = np.random.default_rng(0)
    for scale in scales:
        ent = entropy(scale, vocab, rng)
        for target in targets:
            hits, best_ok, log10p = 0, 0, []
            for i in range(n_seq):
                lm = random_logits(vocab, scale, seed=1000 + i)
                if target == "q-vllm-cw4":
                    toks = generate_vllm_gumbel(VLLM_KEY, lm, n_tokens, seed=i)
                else:
                    toks = generate_sglang_gumbel(SGLANG_KEY, lm, n_tokens, seed=i)
                rep = verifier.verify(token_ids=toks, tokenizer="qwen3")
                hits += rep.verdict == "watermark_detected"
                best_ok += rep.best is not None and rep.best.entry.id == target
                log10p.append(rep.best.adjusted_log_p / math.log(10) if rep.best else 0.0)
            out["cells"].append(
                {
                    "logit_scale": scale,
                    "mean_entropy_nats": round(ent, 2),
                    "target": target,
                    "detected": hits,
                    "routed_to_target": best_ok,
                    "median_log10_adjusted_p": round(float(np.median(log10p)), 1),
                }
            )
            print(out["cells"][-1], file=sys.stderr)
    return out


def throughput_section() -> dict:
    verifier = Verifier(build_ring())
    text = (DATA / "gutenberg-1342.txt").read_text(encoding="utf-8")
    chunks = chunk_words([text], CHUNK_WORDS)[:100]
    verifier.verify(text=chunks[0])  # warm up tokenizers
    start = time.perf_counter()
    tokens = 0
    for c in chunks:
        rep = verifier.verify(text=c)
        tokens += sum(o.result.tokens_examined for o in rep.outcomes if o.result)
    elapsed = time.perf_counter() - start
    return {
        "documents": len(chunks),
        "candidates": len(verifier.candidates()),
        "seconds": round(elapsed, 2),
        "documents_per_second": round(len(chunks) / elapsed, 1),
        "candidate_tokens_per_second": round(tokens / elapsed),
    }


if __name__ == "__main__":
    if sys.argv[1:] == ["--low-entropy"]:
        # Merge a vLLM-only low-entropy positive control into an existing results file.
        path = Path(__file__).parent / "results.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        result["positive_synthetic_low_entropy"] = positive_section((8.0, 12.0, 16.0), ("q-vllm-cw4",))
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        raise SystemExit(0)
    result = {
        "chunk_words": CHUNK_WORDS,
        "fpr": fpr_section(),
        "positive_synthetic": positive_section(),
        "throughput": throughput_section(),
    }
    print(json.dumps(result, indent=2))

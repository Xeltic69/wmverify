"""wmverify: vendor-neutral detection of engine-native LLM text watermarks."""

__version__ = "0.1.0"

from .keyring import KeyEntry, Keyring, KeySource
from .schemes import (
    SCHEMES,
    SGLANG_GUMBEL,
    VLLM_DUAL_KEY_GUMBEL,
    VLLM_GUMBEL,
    DetectionResult,
    create_detector,
)
from .verifier import Report, Verifier

__all__ = [
    "SCHEMES",
    "SGLANG_GUMBEL",
    "VLLM_DUAL_KEY_GUMBEL",
    "VLLM_GUMBEL",
    "DetectionResult",
    "KeyEntry",
    "KeySource",
    "Keyring",
    "Report",
    "Verifier",
    "__version__",
    "create_detector",
]

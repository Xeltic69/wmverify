"""Multi-tokenizer routing.

Watermarks live in token IDs, so each keyring entry names the tokenizer its
model used. Tokenizers are loaded lazily with the Hugging Face ``tokenizers``
package (no ``transformers`` or torch) from a ``tokenizer.json`` file or a Hub
repository id, and text is encoded with ``add_special_tokens=False`` like the
vLLM and SGLang detection examples.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

Encoder = Callable[[str], list[int]]


class TokenizerRegistry:
    def __init__(self, specs: Mapping[str, Mapping[str, Any]], base_dir: Path | None = None):
        self.specs = {name: dict(spec) for name, spec in specs.items()}
        self.base_dir = base_dir or Path.cwd()
        self._encoders: dict[str, Encoder] = {}

    def register(self, name: str, encoder: Encoder) -> None:
        """Register a custom encoder (for tests, or tokenizers not in tokenizers.json form)."""
        self._encoders[name] = encoder

    def names(self) -> list[str]:
        return sorted(set(self.specs) | set(self._encoders))

    def _load(self, name: str) -> Encoder:
        spec = self.specs.get(name)
        if spec is None:
            raise KeyError(f"unknown tokenizer {name!r}")
        from tokenizers import Tokenizer

        if "file" in spec:
            path = Path(spec["file"])
            if not path.is_absolute():
                path = self.base_dir / path
            tok = Tokenizer.from_file(str(path))
        else:
            tok = Tokenizer.from_pretrained(spec["pretrained"], revision=spec.get("revision", "main"))

        def encode(text: str) -> list[int]:
            return list(tok.encode(text, add_special_tokens=False).ids)

        return encode

    def encoder(self, name: str) -> Encoder:
        if name not in self._encoders:
            self._encoders[name] = self._load(name)
        return self._encoders[name]

    def encode(self, name: str, text: str) -> list[int]:
        return self.encoder(name)(text)

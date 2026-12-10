"""Versioned keyring: every watermark configuration a deployment has ever served.

The keyring is a JSON file (format ``wmverify-keyring/1``). Key material is not
required to live in the file: each entry points at a ``key_file`` (for example a
mounted Kubernetes secret) or a ``key_env`` environment variable. Inline ``key``
values are accepted for tests and examples.

Retired entries stay in the keyring and are still tested by default, so text
marked before a rotation remains detectable (backward compatibility).
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import secrets
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .schemes import SCHEMES, SGLANG_GUMBEL, Detector, create_detector

FORMAT = "wmverify-keyring/1"
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
STATUSES = ("active", "retired")


class KeyringError(ValueError):
    pass


@dataclass
class KeySource:
    """Where to read one key from. Exactly one field must be set."""

    key: str | None = None
    key_file: str | None = None
    key_env: str | None = None

    def validate(self, label: str) -> None:
        if sum(v is not None for v in (self.key, self.key_file, self.key_env)) != 1:
            raise KeyringError(f"{label}: set exactly one of key, key_file, key_env")

    def resolve(self, base_dir: Path, label: str) -> str:
        if self.key is not None:
            return str(self.key).strip()
        if self.key_env is not None:
            value = os.environ.get(self.key_env)
            if value is None:
                raise KeyringError(f"{label}: environment variable {self.key_env} is not set")
            return value.strip()
        assert self.key_file is not None
        path = Path(self.key_file)
        if not path.is_absolute():
            path = base_dir / path
        try:
            return path.read_text(encoding="utf-8").strip()
        except OSError as error:
            raise KeyringError(f"{label}: cannot read key file {path}: {error.strerror}") from None

    def to_json(self, name: str = "key") -> dict[str, str]:
        """Serialise as ``name``, ``name_file`` or ``name_env``."""
        names = {"key": name, "key_file": f"{name}_file", "key_env": f"{name}_env"}
        return {names[k]: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_json(cls, data: Mapping[str, Any], name: str = "key") -> KeySource | None:
        source = cls(
            key=data.get(name),
            key_file=data.get(f"{name}_file"),
            key_env=data.get(f"{name}_env"),
        )
        if source.key is None and source.key_file is None and source.key_env is None:
            return None
        return source


@dataclass
class KeyEntry:
    id: str
    scheme: str
    source: KeySource
    tokenizer: str
    params: dict[str, Any] = field(default_factory=dict)
    source_b: KeySource | None = None
    status: str = "active"
    valid_from: str | None = None
    retired_at: str | None = None
    note: str = ""

    def validate(self, tokenizers: Mapping[str, Any]) -> None:
        if not _ID.match(self.id):
            raise KeyringError(f"invalid key id {self.id!r}")
        if self.scheme not in SCHEMES:
            raise KeyringError(f"{self.id}: unknown scheme {self.scheme!r}")
        if self.status not in STATUSES:
            raise KeyringError(f"{self.id}: status must be one of {STATUSES}")
        if self.tokenizer not in tokenizers:
            raise KeyringError(f"{self.id}: tokenizer {self.tokenizer!r} is not defined")
        self.source.validate(self.id)
        if self.source_b is not None:
            if self.scheme != SGLANG_GUMBEL:
                raise KeyringError(f"{self.id}: key_b is only used by {SGLANG_GUMBEL}")
            self.source_b.validate(f"{self.id} (key_b)")
        unknown = set(self.params) - set(SCHEMES[self.scheme].params)
        if unknown:
            raise KeyringError(f"{self.id}: unknown params {sorted(unknown)}")

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id, "scheme": self.scheme, **self.source.to_json()}
        if self.source_b is not None:
            out.update(self.source_b.to_json("key_b"))
        out.update(
            {
                "tokenizer": self.tokenizer,
                "params": self.params,
                "status": self.status,
                "valid_from": self.valid_from,
                "retired_at": self.retired_at,
                "note": self.note,
            }
        )
        return out

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> KeyEntry:
        try:
            source = KeySource.from_json(data) or KeySource()
            return cls(
                id=str(data["id"]),
                scheme=str(data["scheme"]),
                source=source,
                tokenizer=str(data["tokenizer"]),
                params=dict(data.get("params") or {}),
                source_b=KeySource.from_json(data, "key_b"),
                status=str(data.get("status", "active")),
                valid_from=data.get("valid_from"),
                retired_at=data.get("retired_at"),
                note=str(data.get("note", "")),
            )
        except KeyError as error:
            raise KeyringError(f"keyring entry is missing {error.args[0]!r}") from None

    def public_view(self) -> dict[str, Any]:
        """Metadata that is safe to show: never the key material."""
        return {
            "id": self.id,
            "scheme": self.scheme,
            "tokenizer": self.tokenizer,
            "params": self.params,
            "status": self.status,
            "valid_from": self.valid_from,
            "retired_at": self.retired_at,
        }


@dataclass
class Keyring:
    entries: list[KeyEntry] = field(default_factory=list)
    tokenizers: dict[str, dict[str, Any]] = field(default_factory=dict)
    path: Path | None = None

    @property
    def base_dir(self) -> Path:
        return self.path.parent if self.path is not None else Path.cwd()

    def validate(self) -> None:
        ids = [e.id for e in self.entries]
        duplicates = {i for i in ids if ids.count(i) > 1}
        if duplicates:
            raise KeyringError(f"duplicate key ids: {sorted(duplicates)}")
        for name, spec in self.tokenizers.items():
            if not isinstance(spec, dict) or ("file" in spec) == ("pretrained" in spec):
                raise KeyringError(f"tokenizer {name!r}: set exactly one of file, pretrained")
        for entry in self.entries:
            entry.validate(self.tokenizers)

    def get(self, key_id: str) -> KeyEntry:
        for entry in self.entries:
            if entry.id == key_id:
                return entry
        raise KeyringError(f"no key with id {key_id!r}")

    def candidates(self, include_retired: bool = True) -> list[KeyEntry]:
        return [e for e in self.entries if include_retired or e.status == "active"]

    def detector(self, entry: KeyEntry) -> Detector:
        key = entry.source.resolve(self.base_dir, entry.id)
        key_b = entry.source_b.resolve(self.base_dir, entry.id) if entry.source_b else None
        try:
            return create_detector(entry.scheme, key, entry.params, key_b=key_b)
        except ValueError as error:
            raise KeyringError(f"{entry.id}: {error}") from None

    def add(self, entry: KeyEntry) -> None:
        if any(e.id == entry.id for e in self.entries):
            raise KeyringError(f"key id {entry.id!r} already exists")
        entry.validate(self.tokenizers)
        self.entries.append(entry)

    def rotate(
        self,
        old_id: str,
        new_id: str,
        source: KeySource,
        source_b: KeySource | None = None,
        today: str | None = None,
    ) -> KeyEntry:
        """Retire ``old_id`` and add ``new_id`` with the same scheme, params and tokenizer."""
        old = self.get(old_id)
        if old.status != "active":
            raise KeyringError(f"{old_id} is already retired")
        day = today or _dt.date.today().isoformat()
        new = KeyEntry(
            id=new_id,
            scheme=old.scheme,
            source=source,
            tokenizer=old.tokenizer,
            params=dict(old.params),
            source_b=source_b if source_b is not None else old.source_b,
            status="active",
            valid_from=day,
            note=f"rotated from {old_id}",
        )
        self.add(new)
        old.status = "retired"
        old.retired_at = day
        return new

    def to_json(self) -> dict[str, Any]:
        return {
            "format": FORMAT,
            "tokenizers": self.tokenizers,
            "keys": [e.to_json() for e in self.entries],
        }

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path is not None else self.path
        if target is None:
            raise KeyringError("no keyring path")
        self.validate()
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_json(), indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, target)
        self.path = target
        return target

    @classmethod
    def from_json(cls, data: Mapping[str, Any], path: Path | None = None) -> Keyring:
        if data.get("format") != FORMAT:
            raise KeyringError(f"keyring format must be {FORMAT!r}")
        ring = cls(
            entries=[KeyEntry.from_json(e) for e in data.get("keys", [])],
            tokenizers=dict(data.get("tokenizers") or {}),
            path=path,
        )
        ring.validate()
        return ring

    @classmethod
    def load(cls, path: str | Path) -> Keyring:
        p = Path(path)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except OSError as error:
            raise KeyringError(f"cannot read keyring {p}: {error.strerror}") from None
        except json.JSONDecodeError as error:
            raise KeyringError(f"keyring {p} is not valid JSON: {error}") from None
        return cls.from_json(data, path=p)


def generate_key(scheme: str) -> str:
    """Generate a fresh random key in the engine's native notation."""
    value = secrets.randbits(64)
    if scheme.startswith("sglang/"):
        return f"{value:016x}"
    if scheme.startswith("vllm/"):
        return str(value)
    raise KeyringError(f"unknown scheme {scheme!r}")

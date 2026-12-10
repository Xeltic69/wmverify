"""HTTP API with a public tier (verdict only) and a verified-expert tier (scores).

Scores and p-values leak information about the per-token signal; vLLM's
documentation warns that repeated queries can use them to imitate or remove a
watermark. The Code of Practice allows restricting text-watermark detection to
verified expert users and encourages tiered access to detailed results. So the
public tier returns the verdict and the evidence basis, and only bearer tokens
issued for the ``expert`` tier see per-candidate statistics.

Requires the ``server`` extra: ``pip install "wmverify[server] @ git+..."``.
"""

# No "from __future__ import annotations": FastAPI must resolve the local models.
import hashlib
import hmac
import json
import secrets
from pathlib import Path
from typing import Any

from .verifier import Tier, Verifier

TOKENS_FORMAT = "wmverify-tokens/1"


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class TokenStore:
    """API tokens stored as SHA-256 hashes; the clear token is shown once at creation."""

    def __init__(self, entries: list[dict[str, str]] | None = None, path: Path | None = None):
        self.entries = entries or []
        self.path = path

    @classmethod
    def load(cls, path: str | Path) -> "TokenStore":
        p = Path(path)
        if not p.exists():
            return cls([], p)
        data = json.loads(p.read_text(encoding="utf-8"))
        if data.get("format") != TOKENS_FORMAT:
            raise ValueError(f"token file format must be {TOKENS_FORMAT!r}")
        return cls(list(data.get("tokens", [])), p)

    def save(self) -> None:
        if self.path is None:
            raise ValueError("no token file path")
        payload = {"format": TOKENS_FORMAT, "tokens": self.entries}
        self.path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def issue(self, name: str, tier: Tier) -> str:
        if tier not in ("public", "expert"):
            raise ValueError("tier must be public or expert")
        if any(e["name"] == name for e in self.entries):
            raise ValueError(f"token name {name!r} already exists")
        token = "wmv_" + secrets.token_urlsafe(32)
        self.entries.append({"name": name, "tier": tier, "sha256": hash_token(token)})
        return token

    def revoke(self, name: str) -> bool:
        before = len(self.entries)
        self.entries = [e for e in self.entries if e["name"] != name]
        return len(self.entries) != before

    def lookup(self, token: str) -> dict[str, str] | None:
        digest = hash_token(token)
        found = None
        for entry in self.entries:
            if hmac.compare_digest(entry["sha256"], digest):
                found = entry
        return found


def create_app(
    verifier: Verifier,
    tokens: TokenStore | None = None,
    allow_anonymous: bool = True,
    max_chars: int = 200_000,
    alpha: float = 0.01,
) -> Any:
    from fastapi import Depends, FastAPI, Header, HTTPException
    from pydantic import BaseModel, Field

    from . import __version__

    store = tokens or TokenStore()
    app = FastAPI(title="wmverify", version=__version__)

    class DetectRequest(BaseModel):
        text: str | None = Field(default=None, max_length=max_chars)
        token_ids: list[int] | None = Field(default=None, max_length=max_chars)
        tokenizer: str | None = None
        prompt_token_ids: list[int] = Field(default_factory=list, max_length=4096)

    def caller_tier(authorization: str | None = Header(default=None)) -> Tier:
        if authorization is None:
            if allow_anonymous:
                return "public"
            raise HTTPException(status_code=401, detail="missing bearer token")
        scheme, _, token = authorization.partition(" ")
        entry = store.lookup(token.strip()) if scheme.lower() == "bearer" else None
        if entry is None:
            raise HTTPException(status_code=401, detail="invalid token")
        return "expert" if entry["tier"] == "expert" else "public"

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/v1/schemes")
    def schemes(tier: Tier = Depends(caller_tier)) -> dict[str, Any]:
        entries = verifier.candidates()
        out: dict[str, Any] = {
            "schemes": sorted({e.scheme for e in entries}),
            "tokenizers": sorted({e.tokenizer for e in entries}),
            "candidates": len(entries),
        }
        if tier == "expert":
            out["keys"] = [e.public_view() for e in entries]
        return out

    @app.post("/v1/detect")
    def detect(request: DetectRequest, tier: Tier = Depends(caller_tier)) -> dict[str, Any]:
        if (request.text is None) == (request.token_ids is None):
            raise HTTPException(status_code=422, detail="send exactly one of text or token_ids")
        if request.token_ids is not None and request.tokenizer is None:
            raise HTTPException(status_code=422, detail="token_ids require a tokenizer name")
        try:
            report = verifier.verify(
                text=request.text,
                token_ids=request.token_ids,
                tokenizer=request.tokenizer,
                prompt_token_ids=request.prompt_token_ids,
                alpha=alpha,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from None
        result = report.to_dict(tier)
        result["access_tier"] = tier
        return result

    return app

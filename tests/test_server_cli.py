from __future__ import annotations

import json
from pathlib import Path

import pytest

from wmverify.calibrate import calibrate, chunk_words, ks_uniform, read_corpus, wilson_upper
from wmverify.cli import main
from wmverify.keyring import Keyring
from wmverify.server import TokenStore, create_app
from wmverify.verifier import Verifier

from .conftest import ids_to_text, vllm_tokens


@pytest.fixture
def client_and_tokens(ring: Keyring, tmp_path: Path):
    from fastapi.testclient import TestClient

    store = TokenStore.load(tmp_path / "tokens.json")
    expert = store.issue("factcheck", "expert")
    public = store.issue("site", "public")
    store.save()
    app = create_app(Verifier(ring), TokenStore.load(tmp_path / "tokens.json"))
    return TestClient(app), expert, public


def test_server_tiers(client_and_tokens):
    client, expert, public = client_and_tokens
    text = ids_to_text(vllm_tokens("42", 250))
    r = client.post("/v1/detect", json={"text": text})
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] == "watermark_detected" and body["access_tier"] == "public"
    assert "candidates" not in body and "p_value" not in json.dumps(body)
    r = client.post("/v1/detect", json={"text": text}, headers={"Authorization": f"Bearer {public}"})
    assert r.json()["access_tier"] == "public"
    r = client.post("/v1/detect", json={"text": text}, headers={"Authorization": f"Bearer {expert}"})
    body = r.json()
    assert body["access_tier"] == "expert" and body["match"]["key"]["id"] == "vllm-2026a"
    assert len(body["candidates"]) == 3
    assert (
        client.post("/v1/detect", json={"text": text}, headers={"Authorization": "Bearer bad"}).status_code
        == 401
    )
    assert client.post("/v1/detect", json={}).status_code == 422
    assert client.post("/v1/detect", json={"token_ids": [1, 2]}).status_code == 422
    assert client.get("/healthz").json()["status"] == "ok"
    assert "keys" not in client.get("/v1/schemes").json()
    assert len(client.get("/v1/schemes", headers={"Authorization": f"Bearer {expert}"}).json()["keys"]) == 3


def test_server_requires_token_when_anonymous_disabled(ring: Keyring):
    from fastapi.testclient import TestClient

    client = TestClient(create_app(Verifier(ring), TokenStore(), allow_anonymous=False))
    assert client.post("/v1/detect", json={"text": "w1 w2"}).status_code == 401


def test_token_store_revoke(tmp_path: Path):
    store = TokenStore(path=tmp_path / "t.json")
    tok = store.issue("a", "expert")
    assert store.lookup(tok)["name"] == "a"
    with pytest.raises(ValueError):
        store.issue("a", "public")
    assert store.revoke("a") and store.lookup(tok) is None


def test_calibration(ring: Keyring, tmp_path: Path):
    import random

    rnd = random.Random(3)
    docs = [ids_to_text([rnd.randrange(256) for _ in range(300)]) for _ in range(40)]
    corpus = tmp_path / "benign.jsonl"
    corpus.write_text("\n".join(json.dumps({"text": d}) for d in docs), encoding="utf-8")
    chunks = chunk_words(read_corpus([corpus]), 100)
    assert len(chunks) == 120
    result = calibrate(Verifier(ring), chunks, corpus_name="random")
    assert result["corpus"]["documents"] == 120
    assert set(result["keys"]) == {"vllm-2026a", "vllm-dual", "sglang-a"}
    assert result["keys"]["vllm-2026a"]["rates"]["0.01"]["fpr"] <= 0.05
    assert result["family"]["rates"]["0.01"]["flagged"] <= 3
    assert 0 < wilson_upper(0, 100) < 0.05
    assert ks_uniform([0.5]) == 0.5


def test_cli_end_to_end(tmp_path: Path, wordlevel_tokenizer: Path, capsys: pytest.CaptureFixture[str]):
    kr = tmp_path / "ring.json"
    (tmp_path / "a.key").write_text("42", encoding="utf-8")
    assert main(["keyring", "init", str(kr)]) == 0
    assert main(["keyring", "add-tokenizer", str(kr), "toy", "--file", wordlevel_tokenizer.name]) == 0
    assert (
        main(
            [
                "keyring",
                "add",
                str(kr),
                "--id",
                "a",
                "--scheme",
                "vllm/gumbel/philox4x32-10-v1",
                "--tokenizer",
                "toy",
                "--key-file",
                "a.key",
                "--param",
                "context_width=4",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "keyring",
                "add",
                str(kr),
                "--id",
                "s",
                "--scheme",
                "sglang/gumbel/murmur3-x86_32-v1",
                "--tokenizer",
                "toy",
                "--key",
                "abc",
                "--key-b",
                "def",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "keyring",
                "rotate",
                str(kr),
                "--old-id",
                "a",
                "--new-id",
                "b",
                "--key",
                "77",
                "--date",
                "2026-12-10",
            ]
        )
        == 0
    )
    assert main(["keyring", "check", str(kr)]) == 0
    capsys.readouterr()
    assert main(["keyring", "list", str(kr)]) == 0
    listed = capsys.readouterr().out
    assert '"retired"' in listed and "abc" not in listed and "a.key" not in listed
    text_file = tmp_path / "t.txt"
    text_file.write_text(ids_to_text(vllm_tokens("42", 250)), encoding="utf-8")
    assert main(["detect", "--keyring", str(kr), "--file", str(text_file)]) == 0
    out = capsys.readouterr().out
    assert "watermark_detected" in out
    assert main(["detect", "--keyring", str(kr), "--file", str(text_file), "--json", "--tier", "public"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "watermark_detected"
    assert main(["detect", "--keyring", str(kr), "--file", str(text_file), "--active-only"]) == 1
    capsys.readouterr()
    toks = ",".join(map(str, vllm_tokens("42", 100)))
    assert (
        main(["detect-raw", "--scheme", "vllm/gumbel/philox4x32-10-v1", "--key", "42", "--token-ids", toks])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["p_value"] < 1e-10
    assert main(["schemes"]) == 0
    capsys.readouterr()
    corpus = tmp_path / "c.txt"
    corpus.write_text(" ".join(f"w{i % 97}" for i in range(2000)), encoding="utf-8")
    cal = tmp_path / "cal.json"
    assert (
        main(
            [
                "calibrate",
                "--keyring",
                str(kr),
                "--corpus",
                str(corpus),
                "--chunk-words",
                "200",
                "--out",
                str(cal),
            ]
        )
        == 0
    )
    assert json.loads(cal.read_text(encoding="utf-8"))["corpus"]["documents"] == 10
    capsys.readouterr()
    assert (
        main(["detect", "--keyring", str(kr), "--file", str(text_file), "--json", "--calibration", str(cal)])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["calibration"]["key_id"] == "a"
    tokens = tmp_path / "tok.json"
    assert main(["token", "new", "--tokens-file", str(tokens), "--name", "x", "--tier", "expert"]) == 0
    assert capsys.readouterr().out.startswith("wmv_")
    assert main(["keyring", "rotate", str(kr), "--old-id", "a", "--new-id", "c", "--key", "1"]) == 3

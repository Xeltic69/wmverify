"""Command-line interface: ``wmverify --help``."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .keyring import KeyEntry, Keyring, KeyringError, KeySource, generate_key
from .schemes import SCHEMES, create_detector
from .verifier import DEFAULT_MIN_TOKENS, Verifier, load_calibration


def _parse_value(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _params(items: Sequence[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items or []:
        name, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--param expects NAME=VALUE, got {item!r}")
        out[name.strip()] = _parse_value(value.strip())
    return out


def _token_ids(text: str) -> list[int]:
    text = text.strip()
    if text.startswith("["):
        return [int(x) for x in json.loads(text)]
    return [int(x) for x in text.replace(",", " ").split()]


def _source(args: argparse.Namespace, prefix: str = "") -> KeySource | None:
    key = getattr(args, f"{prefix}key", None)
    key_file = getattr(args, f"{prefix}key_file", None)
    key_env = getattr(args, f"{prefix}key_env", None)
    if key is None and key_file is None and key_env is None:
        return None
    return KeySource(key=key, key_file=key_file, key_env=key_env)


def _add_key_source_args(p: argparse.ArgumentParser, prefix: str = "", required: bool = True) -> None:
    flag = "--key-b" if prefix else "--key"
    group = p.add_mutually_exclusive_group(required=required)
    group.add_argument(flag, dest=f"{prefix}key", help="inline key (tests only; prefer a file or env var)")
    group.add_argument(f"{flag}-file", dest=f"{prefix}key_file", help="file containing the key")
    group.add_argument(f"{flag}-env", dest=f"{prefix}key_env", help="environment variable holding the key")


def _print(data: Any) -> None:
    print(json.dumps(data, indent=2, sort_keys=False))


def _read_text(args: argparse.Namespace) -> str | None:
    if args.text is not None:
        return str(args.text)
    if args.file is not None:
        if args.file == "-":
            return sys.stdin.read()
        return Path(args.file).read_text(encoding="utf-8")
    return None


def cmd_schemes(args: argparse.Namespace) -> int:
    _print(
        [
            {
                "id": s.id,
                "engine": s.engine,
                "algorithm": s.algorithm,
                "prf": s.prf,
                "params": list(s.params),
                "source": s.source,
            }
            for s in SCHEMES.values()
        ]
    )
    return 0


def cmd_detect(args: argparse.Namespace) -> int:
    ring = Keyring.load(args.keyring)
    calibration = load_calibration(args.calibration) if args.calibration else None
    verifier = Verifier(ring, calibration=calibration, include_retired=not args.active_only)
    text = _read_text(args)
    token_ids = _token_ids(args.token_ids) if args.token_ids else None
    if (text is None) == (token_ids is None):
        raise SystemExit("give exactly one of --text, --file or --token-ids")
    report = verifier.verify(
        text=text,
        token_ids=token_ids,
        tokenizer=args.tokenizer,
        prompt_token_ids=_token_ids(args.prompt_token_ids) if args.prompt_token_ids else (),
        alpha=args.alpha,
        correction=args.correction,
        min_tokens=args.min_tokens,
    )
    data = report.to_dict(args.tier)
    if args.json:
        _print(data)
    else:
        print(
            f"verdict: {data['verdict']} ({data['candidates_tested']} candidates, "
            f"{args.correction} correction, alpha={args.alpha})"
        )
        if args.tier == "expert":
            for c in data["candidates"]:
                if "error" in c:
                    print(f"  {c['key']['id']:<24} ERROR {c['error']}")
                    continue
                print(
                    f"  {c['key']['id']:<24} {c['key']['scheme']:<40} n={c['num_scored_tokens']:<5} "
                    f"log10p={c['log10_p_value']:.2f} log10p_adj={c['log10_adjusted_p_value']:.2f}"
                )
        for note in data["notes"]:
            print(f"note: {note}")
    return {"watermark_detected": 0, "no_watermark_detected": 1, "inconclusive": 2}.get(data["verdict"], 3)


def cmd_detect_raw(args: argparse.Namespace) -> int:
    source = _source(args)
    assert source is not None
    key = source.resolve(Path.cwd(), "key")
    source_b = _source(args, "key_b_")
    key_b = source_b.resolve(Path.cwd(), "key_b") if source_b else None
    detector = create_detector(args.scheme, key, _params(args.param), key_b=key_b)
    result = detector.detect(
        _token_ids(args.token_ids),
        _token_ids(args.prompt_token_ids) if args.prompt_token_ids else (),
    )
    _print(
        {
            "scheme": result.scheme,
            "num_scored_tokens": result.num_scored_tokens,
            "tokens_examined": result.tokens_examined,
            "repeated_contexts": result.repeated_contexts,
            "score": result.score,
            "z_score": result.z_score,
            "p_value": result.p_value,
            "log10_p_value": result.log_p_value / math.log(10),
            "details": result.details,
        }
    )
    return 0


def cmd_keyring(args: argparse.Namespace) -> int:
    action = args.keyring_action
    if action == "genkey":
        print(generate_key(args.scheme))
        return 0
    path = Path(args.path)
    if action == "init":
        if path.exists() and not args.force:
            raise SystemExit(f"{path} exists (use --force to overwrite)")
        Keyring(path=path).save(path)
        print(f"wrote empty keyring {path}")
        return 0
    ring = Keyring.load(path)
    if action == "list":
        _print({"tokenizers": ring.tokenizers, "keys": [e.public_view() for e in ring.entries]})
        return 0
    if action == "check":
        verifier = Verifier(ring)
        problems = 0
        for entry in ring.entries:
            try:
                verifier.detector(entry)
                verifier.tokenizers.encoder(entry.tokenizer)
                print(f"ok    {entry.id}")
            except Exception as error:
                problems += 1
                print(f"FAIL  {entry.id}: {error}")
        return 1 if problems else 0
    if action == "add-tokenizer":
        if args.name in ring.tokenizers and not args.force:
            raise SystemExit(f"tokenizer {args.name!r} exists")
        spec: dict[str, Any] = {"file": args.file} if args.file else {"pretrained": args.pretrained}
        if args.revision:
            spec["revision"] = args.revision
        ring.tokenizers[args.name] = spec
    elif action == "add":
        source = _source(args)
        assert source is not None
        ring.add(
            KeyEntry(
                id=args.id,
                scheme=args.scheme,
                source=source,
                tokenizer=args.tokenizer,
                params=_params(args.param),
                source_b=_source(args, "key_b_"),
                valid_from=args.valid_from,
                note=args.note or "",
            )
        )
    elif action == "rotate":
        source = _source(args)
        assert source is not None
        new = ring.rotate(args.old_id, args.new_id, source, _source(args, "key_b_"), today=args.date)
        print(f"retired {args.old_id}; added {new.id}")
    elif action == "retire":
        entry = ring.get(args.id)
        entry.status = "retired"
        entry.retired_at = args.date or entry.retired_at
    ring.save()
    print(f"updated {path}")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    from .calibrate import calibrate, chunk_words, read_corpus

    ring = Keyring.load(args.keyring)
    docs = chunk_words(read_corpus(args.corpus), args.chunk_words)
    result = calibrate(
        Verifier(ring),
        docs,
        corpus_name=args.name or "",
        correction=args.correction,
        min_tokens=args.min_tokens,
    )
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out} ({result['corpus']['documents']} documents)")
    else:
        sys.stdout.write(text)
    return 0


def cmd_token(args: argparse.Namespace) -> int:
    from .server import TokenStore

    store = TokenStore.load(args.tokens_file)
    if args.token_action == "new":
        token = store.issue(args.name, args.tier)
        store.save()
        print(token)
        print(f"(stored only as a SHA-256 hash in {args.tokens_file}; copy it now)", file=sys.stderr)
    elif args.token_action == "revoke":
        if not store.revoke(args.name):
            raise SystemExit(f"no token named {args.name!r}")
        store.save()
    else:
        _print([{"name": e["name"], "tier": e["tier"]} for e in store.entries])
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        raise SystemExit('the server needs the extra: pip install "wmverify[server]"') from None
    from .server import TokenStore, create_app

    ring = Keyring.load(args.keyring)
    calibration = load_calibration(args.calibration) if args.calibration else None
    verifier = Verifier(ring, calibration=calibration)
    for entry in ring.entries:  # fail fast on missing keys or tokenizers
        verifier.detector(entry)
    store = TokenStore.load(args.tokens_file) if args.tokens_file else TokenStore()
    app = create_app(verifier, store, allow_anonymous=not args.no_anonymous, alpha=args.alpha)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wmverify",
        description="Detect engine-native LLM text watermarks (vLLM Gumbel/Philox, SGLang "
        "Gumbel/MurmurHash3) across a versioned keyring with multiple-testing correction.",
    )
    parser.add_argument("--version", action="version", version=f"wmverify {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("schemes", help="list supported scheme IDs")
    p.set_defaults(func=cmd_schemes)

    p = sub.add_parser("detect", help="test text or token IDs against every keyring entry")
    p.add_argument("--keyring", required=True)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--text")
    src.add_argument("--file", help="text file, or - for stdin")
    src.add_argument("--token-ids", help="comma/space separated or JSON list")
    p.add_argument("--tokenizer", help="tokenizer name (required with --token-ids)")
    p.add_argument("--prompt-token-ids", help="prompt IDs (SGLang prompt alignment)")
    p.add_argument("--alpha", type=float, default=0.01, help="family-wise significance level")
    p.add_argument("--correction", choices=["holm", "bonferroni", "none"], default="holm")
    p.add_argument(
        "--min-tokens",
        type=int,
        default=DEFAULT_MIN_TOKENS,
        help="below this many scored tokens a negative result is 'inconclusive'",
    )
    p.add_argument("--tier", choices=["public", "expert"], default="expert")
    p.add_argument("--calibration", help="calibration JSON from 'wmverify calibrate'")
    p.add_argument("--active-only", action="store_true", help="skip retired keys")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_detect)

    p = sub.add_parser("detect-raw", help="test token IDs against one scheme and key (no keyring)")
    p.add_argument("--scheme", required=True, choices=list(SCHEMES))
    _add_key_source_args(p)
    _add_key_source_args(p, "key_b_", required=False)
    p.add_argument("--param", action="append", help="scheme parameter NAME=VALUE (repeatable)")
    p.add_argument("--token-ids", required=True)
    p.add_argument("--prompt-token-ids")
    p.set_defaults(func=cmd_detect_raw)

    p = sub.add_parser("keyring", help="create and maintain a keyring file")
    ks = p.add_subparsers(dest="keyring_action", required=True)
    k = ks.add_parser("init", help="create an empty keyring")
    k.add_argument("path")
    k.add_argument("--force", action="store_true")
    k = ks.add_parser("list", help="show entries (never key material)")
    k.add_argument("path")
    k = ks.add_parser("check", help="load every key and tokenizer")
    k.add_argument("path")
    k = ks.add_parser("genkey", help="print a fresh random key for a scheme")
    k.add_argument("--scheme", required=True, choices=list(SCHEMES))
    k = ks.add_parser("add-tokenizer", help="register a tokenizer")
    k.add_argument("path")
    k.add_argument("name")
    g = k.add_mutually_exclusive_group(required=True)
    g.add_argument("--file", help="path to tokenizer.json (relative to the keyring)")
    g.add_argument("--pretrained", help="Hugging Face Hub repository id")
    k.add_argument("--revision")
    k.add_argument("--force", action="store_true")
    k = ks.add_parser("add", help="add a key entry")
    k.add_argument("path")
    k.add_argument("--id", required=True)
    k.add_argument("--scheme", required=True, choices=list(SCHEMES))
    k.add_argument("--tokenizer", required=True)
    _add_key_source_args(k)
    _add_key_source_args(k, "key_b_", required=False)
    k.add_argument("--param", action="append", help="scheme parameter NAME=VALUE")
    k.add_argument("--valid-from")
    k.add_argument("--note")
    k = ks.add_parser("rotate", help="retire a key and add its successor")
    k.add_argument("path")
    k.add_argument("--old-id", required=True)
    k.add_argument("--new-id", required=True)
    _add_key_source_args(k)
    _add_key_source_args(k, "key_b_", required=False)
    k.add_argument("--date", help="ISO date (default: today)")
    k = ks.add_parser("retire", help="mark a key retired (it is still tested)")
    k.add_argument("path")
    k.add_argument("--id", required=True)
    k.add_argument("--date")
    p.set_defaults(func=cmd_keyring)

    p = sub.add_parser("calibrate", help="measure empirical false-positive rates on benign text")
    p.add_argument("--keyring", required=True)
    p.add_argument("--corpus", nargs="+", required=True, help=".jsonl ({'text':...}) or text files")
    p.add_argument("--chunk-words", type=int, help="split documents into N-word windows")
    p.add_argument("--min-tokens", type=int, default=0, help="skip documents with fewer scored tokens")
    p.add_argument("--correction", choices=["holm", "bonferroni", "none"], default="holm")
    p.add_argument("--name", help="corpus label stored in the result")
    p.add_argument("--out")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("token", help="manage API tokens for the server")
    ts = p.add_subparsers(dest="token_action", required=True)
    t = ts.add_parser("new")
    t.add_argument("--tokens-file", required=True)
    t.add_argument("--name", required=True)
    t.add_argument("--tier", choices=["public", "expert"], required=True)
    t = ts.add_parser("revoke")
    t.add_argument("--tokens-file", required=True)
    t.add_argument("--name", required=True)
    t = ts.add_parser("list")
    t.add_argument("--tokens-file", required=True)
    p.set_defaults(func=cmd_token)

    p = sub.add_parser("serve", help="run the HTTP detection API")
    p.add_argument("--keyring", required=True)
    p.add_argument("--tokens-file")
    p.add_argument("--calibration")
    p.add_argument("--no-anonymous", action="store_true", help="require a token for the public tier")
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except KeyringError as error:
        print(f"error: {error}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())

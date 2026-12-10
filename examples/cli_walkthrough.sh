#!/usr/bin/env sh
# CLI walkthrough. Needs network once to fetch the Qwen tokenizer from the Hugging Face Hub.
set -e
wmverify keyring init ring.json
wmverify keyring add-tokenizer ring.json qwen3 --pretrained Qwen/Qwen3-0.6B
wmverify keyring genkey --scheme vllm/gumbel/philox4x32-10-v1 > key-2026a.txt
wmverify keyring add ring.json --id prod-2026a --scheme vllm/gumbel/philox4x32-10-v1 \
  --tokenizer qwen3 --key-file key-2026a.txt --param context_width=4 --valid-from 2026-08-02
# Rotate: the old key is retired but still tested.
wmverify keyring genkey --scheme vllm/gumbel/philox4x32-10-v1 > key-2026b.txt
wmverify keyring rotate ring.json --old-id prod-2026a --new-id prod-2026b --key-file key-2026b.txt
wmverify keyring check ring.json
wmverify keyring list ring.json
# Calibrate on benign text you control, then detect.
wmverify calibrate --keyring ring.json --corpus benign.jsonl --chunk-words 300 --out calibration.json
wmverify detect --keyring ring.json --file suspicious.txt --calibration calibration.json
# Serve: issue an expert token, then start the API.
wmverify token new --tokens-file tokens.json --name factcheck-desk --tier expert
wmverify serve --keyring ring.json --tokens-file tokens.json --calibration calibration.json

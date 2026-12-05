#!/bin/bash
# Estimated total download size: about 4.9 GB
# Estimated disk usage after extraction: about 4.9 GB
#
# Fetches the public artifacts needed to (re)build the gym's fixed bundles:
#   - GSM8K (openai/gsm8k) train/test questions and answers
#   - Qwen/Qwen3-1.7B-Base (the fixed answer generator)
#   - cross-encoder/stsb-roberta-large (the fixed similarity model)
# Scoring a method needs none of them: the bundles in data/gsm8k_uq/ and
# eval/test/ are tracked in git. Every fetch is idempotent.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/downloads

if [ ! -s data/downloads/gsm8k/test.jsonl ] || [ ! -s data/downloads/gsm8k/train.jsonl ]; then
  mkdir -p data/downloads/gsm8k
  python - <<'PY'
import json
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

root = Path("data/downloads/gsm8k")
for split in ["train", "test"]:
    file_path = hf_hub_download(
        repo_id="openai/gsm8k",
        repo_type="dataset",
        filename=f"main/{split}-00000-of-00001.parquet",
        local_dir="data/downloads/hf_gsm8k_raw",
    )
    df = pd.read_parquet(file_path)
    with (root / f"{split}.jsonl").open("w") as handle:
        for record in df.to_dict(orient="records"):
            handle.write(json.dumps({"question": record["question"], "answer": record["answer"]}) + "\n")
PY
fi

if [ ! -s data/downloads/Qwen3-1.7B-Base/model.safetensors ]; then
  python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Qwen/Qwen3-1.7B-Base",
    local_dir="data/downloads/Qwen3-1.7B-Base",
    allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "LICENSE"],
)
PY
fi

if [ ! -s data/downloads/cross-encoder-stsb-roberta-large/model.safetensors ]; then
  python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="cross-encoder/stsb-roberta-large",
    local_dir="data/downloads/cross-encoder-stsb-roberta-large",
    allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                    "vocab.json", "merges.txt", "model.safetensors"],
)
PY
fi

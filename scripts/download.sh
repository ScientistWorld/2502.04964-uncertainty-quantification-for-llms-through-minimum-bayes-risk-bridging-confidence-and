#!/bin/bash
# Estimated total download size: about 5.9 GB
# Estimated disk usage after extraction: about 5.9 GB
set -euo pipefail

cd /home/user
mkdir -p data/downloads

if [ ! -e data/downloads/gsm8k ]; then
  mkdir -p data/downloads/gsm8k
  python - <<'PY'
from huggingface_hub import hf_hub_download
from pathlib import Path
import json
try:
    import pandas as pd
except ImportError as exc:
    raise SystemExit("pandas is required for GSM8K parquet conversion") from exc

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

if [ ! -e data/downloads/Qwen3-1.7B/config.json ]; then
  hf download Qwen/Qwen3-1.7B --local-dir data/downloads/Qwen3-1.7B
fi

if [ ! -e data/downloads/cross-encoder-stsb-roberta-large/config.json ]; then
  hf download cross-encoder/stsb-roberta-large \
    --include config.json \
    --include tokenizer.json \
    --include tokenizer_config.json \
    --include special_tokens_map.json \
    --include vocab.json \
    --include merges.txt \
    --include model.safetensors \
    --local-dir data/downloads/cross-encoder-stsb-roberta-large
fi

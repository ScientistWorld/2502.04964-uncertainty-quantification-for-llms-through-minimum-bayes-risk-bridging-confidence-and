#!/bin/bash
set -euo pipefail

uv pip install --system \
  torch \
  transformers \
  accelerate \
  sentence-transformers \
  huggingface_hub \
  pandas \
  pyarrow \
  numpy \
  tqdm

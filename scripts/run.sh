#!/bin/bash
set -euo pipefail

cd /home/user

LIMIT=64 SAMPLES=6 SIMILARITY=cross_encoder bash scripts/method.sh

#!/bin/bash
set -euo pipefail
source "$HOME/m5-research-causal-1797159206/.venv/bin/activate"
DIR="$HOME/m5-qwen3-4b"
mkdir -p "$DIR"
URL=https://huggingface.co/mlx-community/Qwen3-4B-4bit/resolve/4dcb3d1
for f in config.json model.safetensors model.safetensors.index.json tokenizer.json tokenizer_config.json special_tokens_map.json added_tokens.json merges.txt vocab.json; do
  if [ ! -s "$DIR/$f" ]; then
    curl -fL --retry 2 -C - "$URL/$f" -o "$DIR/$f.tmp"
    mv "$DIR/$f.tmp" "$DIR/$f"
  fi
done
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
caffeinate -i python -m mlx_lm chat --model "$DIR" --max-tokens 1024

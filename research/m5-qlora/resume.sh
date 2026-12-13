#!/bin/bash
set -euo pipefail
export MODE="${1:-causal}"
ROOT="$(find "$HOME" -maxdepth 1 -type d -name "m5-research-$MODE-*" | sort | tail -1)"
test -n "$ROOT"
cd "$ROOT"
source .venv/bin/activate
mkdir -p model
URL=https://huggingface.co/mlx-community/gemma-3-1b-it-4bit/resolve/2d44e83dc9e80843d22fb941d3d699a0b1351aa6
for FILE in config.json model.safetensors tokenizer.json tokenizer_config.json; do
  if [ ! -s "model/$FILE" ]; then
    curl -fL --retry 2 "$URL/$FILE" -o "model/$FILE.tmp"
    mv "model/$FILE.tmp" "model/$FILE"
  fi
done
for FILE in model.safetensors.index.json tokenizer.model special_tokens_map.json added_tokens.json preprocessor_config.json generation_config.json chat_template.jinja; do
  if [ ! -s "model/$FILE" ]; then
    if curl -fL "$URL/$FILE" -o "model/$FILE.tmp"; then
      mv "model/$FILE.tmp" "model/$FILE"
    else
      rm -f "model/$FILE.tmp"
    fi
  fi
done
export MODEL="$PWD/model"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [ ! -s baseline-summary.json ]; then
  caffeinate -i python -u experiment.py baseline 2>&1 | tee baseline.log
fi
caffeinate -i python -m mlx_lm.lora --model "$MODEL" --train --data data --fine-tune-type lora --num-layers 8 --batch-size 4 --iters 500 --learning-rate 1e-4 --max-seq-length 512 --adapter-path adapters 2>&1 | tee training.log
caffeinate -i python -u experiment.py trained 2>&1 | tee trained.log
cat baseline-summary.json trained-summary.json

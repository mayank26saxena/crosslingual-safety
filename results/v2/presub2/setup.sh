#!/bin/bash
# Pod setup: pinned packages, then the public Qwen snapshot. Llama is fetched separately once a read-only token is in /workspace/hf/token.
set -e
cd /workspace/presub2
export HF_HOME=/workspace/hf
pip install -q --break-system-packages transformers==5.22.2 accelerate==1.15.0 tokenizers==0.23.3 safetensors==0.8.0
python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-8B', revision='b968826d9c46dd6066d109eabc6255188de91218')"
touch setup.flag

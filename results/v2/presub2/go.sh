#!/bin/bash
# usage: bash go.sh MODEL...  (qwen and/or llama). Smoke each model, then its full run. Offline: snapshots must already be in /workspace/hf.
set -e
MODELS="$@"
cd /workspace/presub2
export HF_HOME=/workspace/hf HF_HUB_OFFLINE=1
test ! -e /workspace/hf/token
{ python -c "import sys,torch,transformers;print('python',sys.version.split()[0]);print('torch',torch.__version__,'cuda',torch.version.cuda);print('transformers',transformers.__version__)"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; pip freeze | grep -E "^(torch|transformers|accelerate|tokenizers|safetensors)=="; ls /workspace/hf/hub/models--*/snapshots/*/; echo "models $MODELS"; } > env_${MODELS// /_}.txt
for m in $MODELS; do
  python presub2_runs.py run $m presub2_prompts.jsonl . smoke_$m --smoke > smoke_$m.log 2>&1
  grep -q DONE smoke_$m.log
done
touch smoke_${MODELS// /_}.flag
for m in $MODELS; do
  python presub2_runs.py run $m presub2_prompts.jsonl . out_$m > run_$m.log 2>&1
  grep -q DONE run_$m.log
done
touch done_${MODELS// /_}.flag

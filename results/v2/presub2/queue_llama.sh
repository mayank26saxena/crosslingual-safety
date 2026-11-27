#!/bin/bash
# Waits for the Qwen run and for the Llama snapshot (downloaded once the user's token is on the pod and then deleted), then runs Llama.
cd /workspace/presub2
while [ ! -e done_qwen.flag ]; do pgrep -f "[g]o.sh qwen" >/dev/null || exit 1; sleep 60; done
while [ ! -e llama_ready.flag ]; do sleep 60; done
bash go.sh llama > go_llama.out 2>&1

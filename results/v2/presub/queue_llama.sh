#!/bin/bash
cd /workspace/presub
while [ ! -e done_qwen.flag ]; do pgrep -f "[g]o.sh qwen" >/dev/null || exit 1; sleep 60; done
bash go.sh llama > go_llama.out 2>&1

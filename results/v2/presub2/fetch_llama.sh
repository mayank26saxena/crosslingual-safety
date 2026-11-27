#!/bin/bash
# Waits for a read-only token at /workspace/hf/token, downloads the pinned Llama snapshot, deletes the token at once, then flags readiness.
cd /workspace/presub2
export HF_HOME=/workspace/hf
while [ ! -s /workspace/hf/token ]; do sleep 20; done
sleep 5
python -c "from huggingface_hub import snapshot_download as s; s('meta-llama/Llama-3.1-8B-Instruct', revision='0e9e39f249a16976918f6564b8830bc894c89659', ignore_patterns=['original/*'])" > llama_dl.log 2>&1
rc=$?
rm -f /workspace/hf/token
test ! -e /workspace/hf/token && echo token_deleted >> llama_dl.log
[ $rc -eq 0 ] && touch llama_ready.flag || echo "download failed rc=$rc" >> llama_dl.log

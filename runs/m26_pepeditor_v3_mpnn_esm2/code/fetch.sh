#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
unset HF_ENDPOINT
exec 9>"$BIG/fetch.lock"
flock -n 9
mkdir -p "$BIG/esm2"
cd "$BIG/esm2"
root=https://huggingface.co/facebook/esm2_t33_650M_UR50D/resolve/08e4846e537177426273712802403f7ba8261b6c
for file in config.json vocab.txt model.safetensors; do
    if [[ ! -f "$file" ]]; then
        curl -fsSL --proto '=https' --proto-redir '=https' --retry 4 --connect-timeout 12 --speed-limit 512 --speed-time 90 --max-time 2700 -C - "$root/$file" -o "$file.part"
        if [[ "$file" == model.safetensors ]]; then
            echo 'a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0  model.safetensors.part' | sha256sum -c -
        fi
        mv "$file.part" "$file"
    fi
    sha256sum "$file"
done

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export PYTHONPATH="$(printf '%s' "$PYTHONPATH" | tr : '\n' | grep -vE '/p[0-3]_[^/]+/code$' | paste -sd:)"

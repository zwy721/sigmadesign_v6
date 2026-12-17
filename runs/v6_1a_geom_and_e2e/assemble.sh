source runs/v6_1a_geom_and_e2e/run_env.sh
if [[ ${1:-} == cpu ]]; then export CUDA_VISIBLE_DEVICES=''; fi
exec "$PY" -B -u "$R/code/assembly.py" "$@" >> "$R/logs/assembly.log" 2>&1

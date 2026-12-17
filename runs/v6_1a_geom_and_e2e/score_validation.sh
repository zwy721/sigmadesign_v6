source runs/v6_1a_geom_and_e2e/run_env.sh
export CUDA_VISIBLE_DEVICES=''
exec "$PY" -B -u "$R/code/deep.py" >> "$R/logs/deep.log" 2>&1

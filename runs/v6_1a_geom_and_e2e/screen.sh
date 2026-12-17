source runs/v6_1a_geom_and_e2e/run_env.sh
export CUDA_VISIBLE_DEVICES=''
"$PY" -B -u "$R/code/panels.py" >> "$R/logs/screen.log" 2>&1

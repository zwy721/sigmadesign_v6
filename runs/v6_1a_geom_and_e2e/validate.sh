source runs/v6_1a_geom_and_e2e/run_env.sh
exec "$PY" -B -u "$R/code/validation.py" "$@" >> "$R/logs/validation.log" 2>&1

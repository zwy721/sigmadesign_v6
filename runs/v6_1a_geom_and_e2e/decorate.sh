source runs/v6_1a_geom_and_e2e/run_env.sh
test -s "$R/ASSEMBLY.json"
exec "$PY" -B -u "$R/code/decorate.py" >> "$R/logs/decoration.log" 2>&1

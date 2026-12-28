set -euo pipefail
source "$(dirname "$0")/env.sh"
exec 9>"$BIG/b2b.lock"
flock 9
sha256sum -c --quiet code/{gate,fit,resume,after}.sha256
choice=$("$PY" -B -c 'from finish31 import review;print(int(review()[3]["eligible"]))')
if [[ $choice == 1 ]]; then
    "$PY" -Bu code/own31.py dev31
    "$PY" -Bu code/redock31.py
    "$PY" -Bu code/score31.py
else
    test "$choice" = 0
fi
"$PY" -Bu code/finish31.py
sha256sum -c --quiet ARTIFACTS.sha256

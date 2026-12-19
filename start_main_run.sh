#!/bin/bash
# Start (or continue) the main study in the background, independent of Spyder
# and of the remote desktop session. Safe to run again: an unfinished run of
# the same code is continued and its finished cases are kept.
cd "$(dirname "$0")" || exit 1
PYTHON="$(cat python_environment.txt 2>/dev/null)"
[ -x "$PYTHON" ] || PYTHON="$(command -v python3)"
if [ -f main_run.pid ] && kill -0 "$(cat main_run.pid)" 2>/dev/null; then
    echo "The study is already running (process $(cat main_run.pid)). Use: bash run_status.sh"
    exit 0
fi
[ -n "$1" ] && export KOSOVO_DRAWS="$1"   # optional: draws per year for this start
nohup setsid "$PYTHON" -u pypsaks.py >> main_run.log 2>&1 &
echo $! > main_run.pid
echo "Started in the background (process $!)."
echo "Progress:  bash run_status.sh"
echo "Full log:  tail -f main_run.log"

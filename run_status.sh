#!/bin/bash
# Show how far the main study is. Reads only; changes nothing.
cd "$(dirname "$0")" || exit 1
if [ -f main_run.pid ] && kill -0 "$(cat main_run.pid)" 2>/dev/null; then
    echo "Running (process $(cat main_run.pid))."
else
    echo "Not running now. If it did not finish, continue with: bash start_main_run.sh"
fi
grep -E "^\[SHARED [0-9]+/[0-9]+\]" main_run.log 2>/dev/null | tail -n 1
grep -E "^\[QUEUE RUNNING\]|^\[RESTART\]|^\[CASE FAILED\]|^\[STOPPED\]|^Completed" main_run.log 2>/dev/null | tail -n 4
echo "Load: $(cut -d' ' -f1-3 /proc/loadavg)   $(free -g | awk '/Mem/{print "memory used "$3" GB, available "$7" GB"}')"

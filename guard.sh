#!/bin/sh
# Run a job command with a hard timeout and a stale-log kill.
# usage: guard.sh <timeout, e.g. 3h> <stale minutes> <log file> <command...>
# The command's stdout/stderr are appended to <log file>; if the log stops growing for <stale minutes>, the job is killed.
set -u
T=$1; S=$2; LOG=$3; shift 3
timeout --kill-after=60 "$T" "$@" >> "$LOG" 2>&1 &
P=$!
while kill -0 $P 2>/dev/null; do
  sleep 60
  age=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
  if [ $age -gt $(( S * 60 )) ]; then
    echo "GUARD: log stale ${age}s > ${S}min, killing" >> "$LOG"
    pkill -TERM -P $P; kill -TERM $P; sleep 30; pkill -KILL -P $P; kill -KILL $P 2>/dev/null
    exit 124
  fi
done
wait $P; rc=$?
[ $rc -eq 124 ] && echo "GUARD: hard timeout $T hit" >> "$LOG"
exit $rc

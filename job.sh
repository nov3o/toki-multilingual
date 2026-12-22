#!/bin/bash
# job.sh <commit> <overall timeout> <run list> <results dir>: one CPU job (runai, --backoff-limit 0) under guard.sh:
# hard overall timeout, killed if the log is stale for 15 min (run.sh writes a heartbeat every 60 s), no retries.
# Clones this repo at <commit>, makes a venv with tokenizers 0.23.3 in /tmp, runs run.sh on <run list>.
W=/mloscratch/homes/badanin/tm; C=$1; T=$2; LIST=$3; RES=$4; LOG=$RES.log; mkdir -p $RES
echo "$(date) job start on $(hostname), $(nproc) cpus, $(grep -m1 'model name' /proc/cpuinfo)" >> $LOG
git clone -q https://github.com/nov3o/toki-multilingual /tmp/repo && git -C /tmp/repo checkout -q $C || { echo "clone failed" >> $LOG; exit 1; }
uv venv -q /tmp/v >> $LOG 2>&1 && uv pip install -q -p /tmp/v "tokenizers==0.23.3" >> $LOG 2>&1 || { echo "venv failed" >> $LOG; exit 1; }
export TM_DATA=$W/data TM_BIN=$W/bin TM_PY=/tmp/v/bin/python
sh /tmp/repo/guard.sh $T 15 $LOG bash /tmp/repo/run.sh $RES /tmp/repo/$LIST
rc=$?; echo "$(date) job end rc=$rc" >> $LOG; exit $rc

#!/bin/bash
# job.sh <overall timeout> <results dir>: the whole grid in one CPU job (runai, --backoff-limit 0), under guard.sh:
# hard overall timeout, killed if the log is stale for 15 min (run.sh writes a heartbeat every 60 s), no retries.
W=/mloscratch/homes/badanin/tm; LOG=$2.log; mkdir -p $2
export TM_DATA=$W/data TM_BIN=$W/bin TM_PY=$W/venv/bin/python
echo "$(date) job start on $(hostname), $(nproc) cpus" >> $LOG
sh $W/repo/guard.sh $1 15 $LOG bash $W/repo/run.sh $2
rc=$?; echo "$(date) job end rc=$rc" >> $LOG; exit $rc

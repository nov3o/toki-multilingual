#!/bin/bash
# run.sh <results_dir> [run list, default: all of grid.py list]: every run of grid.py, one at a time, pinned to exactly <threads> cores from core 0.
# Env: TM_DATA (data dir), TM_BIN (dir with tmbench-pc, tmbench-p2501, tmbench-hfmain), TM_PY (python of the venv
# with tokenizers 0.23.3, also used for templates and the parity eval).
# Each run has its own timeout (timeout_for below); a run that times out is written as TIMEOUT and the grid goes on
# (no retry). A heartbeat line every 60 s keeps the log fresh for guard.sh while a long run is alive.
set -u
cd "$(dirname "$0")"; RES=$1; mkdir -p $RES/runs; TSV=$RES/results.tsv
D=$TM_DATA; B=$TM_BIN; PY=$TM_PY
[ -f $TSV ] || echo -e "axis\tsize_mb\tthreads\tpretok\tvocab\tnorm\tnlang\ttrainer\trep\twall_s\tpeak_gb\ttrain_s\tfeed_s\tmerges\tmerges_md5\tmae\tmse\tstatus" > $TSV
$PY make_templates.py templates || exit 1
timeout_for() {  # <trainer> <size_mb> <threads> -> seconds
    [ "$3" = 1 ] && case $1 in h1974*) echo 21600; return;; esac
    case $1/$2 in
        h1974*/100) echo 3600 ;;  h1974*/*) echo 10800 ;;
        */100) echo 900 ;;  */1000) echo 2700 ;;  *) echo 10800 ;;
    esac
}
{ [ $# -ge 2 ] && cat $2 || python3 grid.py list; } | while read axis size th pt v nm nl tr rep; do
    key="$axis\t$size\t$th\t$pt\t$v\t$nm\t$nl\t$tr\t$rep\t"
    grep -qP "^$key" $TSV && continue
    langs=$(python3 -c "import grid; print(','.join(r[0] for r in grid.langs()[:$nl]))")
    bl=0; case $pt in bytelevel|llama3|gpt4o) bl=1;; esac
    build=$(python3 -c "import grid; print(grid.TRAINERS['$tr'][0])"); kind=$(python3 -c "import grid; print(grid.TRAINERS['$tr'][1])")
    o=$RES/runs/${axis}_${size}_${th}_${pt}_${v}_${nm}_${nl}_${tr}_${rep}; rm -rf $o; mkdir -p $o
    if [ $tr = h1974py ]; then cmd="$PY py1974.py $D $langs $((size * 1000000)) $v $pt $nm $o"
    else cmd="$B/tmbench-$build $kind templates/${pt}_${nm}.json $D $langs $((size * 1000000)) $v $o $bl"; fi
    T=$(timeout_for $tr $size $th); echo "$(date +%T) RUN $axis $size MB $th thr $pt $v $nm $nl langs $tr rep $rep (timeout $T s)"
    ( while sleep 60; do echo "$(date +%T) .. $tr running"; done ) & hb=$!
    RAYON_NUM_THREADS=$th timeout --kill-after=60 $T taskset -c 0-$((th - 1)) python3 tm.py $cmd < /dev/null > $o/log 2>&1; rc=$?
    kill $hb 2>/dev/null; wait $hb 2>/dev/null
    tmline=$(grep "^TM " $o/log | tail -1)
    wall=$(echo "$tmline" | sed -n 's/.*wall_s=\([0-9.]*\).*/\1/p'); peak=$(echo "$tmline" | sed -n 's/.*peak_gb=\([0-9.]*\).*/\1/p')
    trs=$(sed -n 's/.*train_s=\([0-9.]*\).*/\1/p' $o/log | tail -1); fds=$(sed -n 's/.*feed_s=\([0-9.]*\).*/\1/p' $o/log | tail -1)
    if [ $rc -eq 124 ] || [ $rc -eq 137 ]; then st=TIMEOUT
    elif [ -s $o/merges.txt ] && echo "$tmline" | grep -q "rc=0"; then st=ok
    else st=FAIL; fi
    nm_=-; md5=-; mae=-; mse=-
    if [ $st = ok ]; then
        nm_=$(grep -vc "^#version" $o/merges.txt); md5=$(grep -v "^#version" $o/merges.txt | md5sum | cut -c1-12)
        ev=$(timeout 1800 $PY parity_eval.py $D $o $pt $nm $langs 2>>$o/log < /dev/null) && echo "$ev" > $o/parity.json
        mae=$(echo "$ev" | python3 -c "import json,sys; print(round(json.load(sys.stdin)['mae'], 5))" 2>/dev/null || echo -)
        mse=$(echo "$ev" | python3 -c "import json,sys; print(round(json.load(sys.stdin)['mse'], 6))" 2>/dev/null || echo -)
    fi
    echo -e "$key${wall:--}\t${peak:--}\t${trs:--}\t${fds:--}\t$nm_\t$md5\t$mae\t$mse\t$st" >> $TSV
    echo "$(date +%T) DONE $tr $st wall ${wall:--} s peak ${peak:--} GB mae $mae"
    rm -f $o/vocab.txt $o/vocab.json   # merges.txt + parity.json + log are kept
done
echo GRID_DONE

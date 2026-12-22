#!/bin/bash
# submit.sh <commit> <results name>: one runai CPU job per jobs/job<k>.txt, all on the v100 node pool (Xeon Gold 6240)
# so the timings are comparable. No GPU, --backoff-limit 0 (no retries), overall timeout per job from its estimate.
C=$1; N=$2; W=/mloscratch/homes/badanin/tm
python3 grid.py shard ${TM_JOBS:-10} jobs | grep -E "${ONLY:-.}" | while read j _ _ _ est _; do j=${j%:}
    h=$(python3 -c "import math; print(math.ceil(2.5 * float('$est') + 1))")
    runai submit tm-$N-$j -p mlo-badanin -i ic-registry.epfl.ch/mlo/mlo-base:uv1 -g 0 --cpu 17 \
        --memory 96G --node-pools v100 --backoff-limit 0 \
        --existing-pvc claimname=mlo-scratch,path=/mloscratch --run-as-uid 251775 --run-as-gid 83070 \
        --command -- bash -c "curl -sL https://raw.githubusercontent.com/nov3o/toki-multilingual/$C/job.sh > /tmp/job.sh && bash /tmp/job.sh $C ${h}h jobs/$j.txt $W/results/$N/$j"
done

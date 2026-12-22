# wall time and peak RSS of a command and its children (the pods have no /usr/bin/time)
import resource, subprocess, sys, time
t = time.time(); r = subprocess.run(sys.argv[1:]).returncode
print(f"TM wall_s={time.time() - t:.2f} peak_gb={resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1048576:.2f} rc={r}", flush=True)

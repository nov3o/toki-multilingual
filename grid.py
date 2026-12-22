"""The benchmark grid: the default setting, then one axis at a time (as in the toki benchmark), plus the language axis.

Default: 1 GB in total, 8 languages (equal bytes each), 8 threads, GPT-2 byte-level, vocab 131072, no normalizer.
  python3 grid.py list        -> one line per run: axis size_mb threads pretok vocab norm nlang trainer rep
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = dict(size_mb=1000, threads=8, pretok="bytelevel", vocab=131072, norm="none", nlang=8)
AXES = {
    "threads": [1, 2, 4, 16],
    "vocab": [32768, 65536, 262144],
    "size_mb": [100, 10000],
    "nlang": [1, 2, 4, 16, 32],
}
# trainer -> (build, kind); h1974py is HF #1974 through the released Python package (tokenizers 0.23.3)
TRAINERS = {
    "compact": ("pc", "plain"), "t2501": ("p2501", "plain"),
    "pcompact": ("pc", "parity"), "p2501": ("p2501", "parity"),
    "h1974": ("hfmain", "parity"),
}
REPS = [int(x) for x in os.environ.get("TM_REPS", "1").split(",")]   # repeat numbers to run (r1 = 1; reruns 2,3)
# h1974py: default setting only (Python vs Rust check)
SKIP = {("h1974", "size_mb", 10000), ("h1974py", "size_mb", 10000)}   # too slow: shown as "not run"


def langs(path=os.path.join(HERE, "langs.tsv")):
    order = os.environ.get("TM_LANGS")      # optional comma-separated codes to reorder / replace the list
    rows = [l.rstrip("\n").split("\t") for l in open(path) if l.strip() and not l.startswith("#")]
    if order:
        by = {r[0]: r for r in rows}
        rows = [by[c] for c in order.split(",")]
    return rows


def settings():
    yield "default", dict(DEFAULT)
    for axis, vals in AXES.items():
        for v in vals:
            s = dict(DEFAULT); s[axis] = v
            yield axis, s


def runs():
    for axis, s in settings():
        for t in TRAINERS:
            if (t, axis, s.get(axis)) in SKIP or (t == "h1974py" and axis != "default"):
                continue
            for r in REPS:
                yield axis, s, t, r


def bytes_needed():
    need = {}
    codes = [r[0] for r in langs()]
    for _, s in settings():
        for c in codes[: s["nlang"]]:
            need[c] = max(need.get(c, 0), s["size_mb"] * 10**6 // s["nlang"])
    return need


MEASURED = {}
for _f in __import__("glob").glob(os.path.join(HERE, "results/r1/*.tsv")):
    for _r in __import__("csv").DictReader(open(_f), delimiter="\t"):
        MEASURED[(_r["size_mb"], _r["threads"], _r["vocab"], _r["nlang"], _r["trainer"])] = float(_r["wall_s"])


def cost(s, t):
    k = (str(s["size_mb"]), str(s["threads"]), str(s["vocab"]), str(s["nlang"]), t)
    if k in MEASURED:                       # measured wall time from the first pass
        return MEASURED[k]
    """rough seconds of one run, from the 100 MB calibration and the earlier 1 GB runs (only to balance the jobs)"""
    base = 2400 if t.startswith("h1974") else 60
    f = {1: 5, 2: 3, 4: 1.7, 8: 1, 16: 0.8}[s["threads"]] * {32768: 0.4, 65536: 0.6, 131072: 1, 262144: 1.6}[s["vocab"]]
    f *= {100: 0.13, 1000: 1, 10000: 12}[s["size_mb"]] * {1: 0.5, 2: 1.2, 4: 0.8, 8: 1, 16: 1.5, 32: 2.5}[s["nlang"]]
    return base * f


def shards(n):
    """longest runs first, each to the job with the least work so far"""
    jobs = [[0.0, []] for _ in range(n)]
    for axis, s, t, r in sorted(runs(), key=lambda x: -cost(x[1], x[2])):
        j = min(jobs, key=lambda x: x[0]); j[0] += cost(s, t); j[1].append((axis, s, t, r))
    return jobs


def line(axis, s, t, r):
    return f'{axis} {s["size_mb"]} {s["threads"]} {s["pretok"]} {s["vocab"]} {s["norm"]} {s["nlang"]} {t} {r}'


if __name__ == "__main__":
    if sys.argv[1] == "list":
        for axis, s, t, r in runs():
            print(line(axis, s, t, r))
    elif sys.argv[1] == "shard":      # shard <n> <dir>: dir/job<k>.txt run lists, est. hours per job
        os.makedirs(sys.argv[3], exist_ok=True)
        for k, (c, rs) in enumerate(shards(int(sys.argv[2]))):
            open(f"{sys.argv[3]}/job{k}.txt", "w").write("".join(line(*x) + "\n" for x in rs))
            print(f"job{k}: {len(rs)} runs, est {c / 3600:.1f} h")
    elif sys.argv[1] == "need":
        n = bytes_needed(); print(n, sum(n.values()) / 1e9, "GB")

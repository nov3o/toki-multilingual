"""readme_tables.py: medians over results/r*/*.tsv -> README tables (prints them; --write replaces them in README.md)"""
import csv, glob, collections, statistics as S, sys
d = collections.defaultdict(list)
for f in glob.glob("results/r*/*.tsv"):
    for r in csv.DictReader(open(f), delimiter="\t"):
        if r["trainer"] != "h1974py" and r["status"] == "ok":
            d[(r["size_mb"], r["threads"], r["vocab"], r["nlang"], r["trainer"])].append(r)
T = ["t2501", "compact", "p2501", "pcompact", "h1974"]
DEF = dict(size_mb="1000", threads="8", vocab="131072", nlang="8")
def key(**kw):
    s = dict(DEF); s.update({k: str(v) for k, v in kw.items()}); return (s["size_mb"], s["threads"], s["vocab"], s["nlang"])
def m(k, t, f):
    v = [float(r[f]) for r in d.get(k + (t,), [])]
    return S.median(v) if v else None
def cell(k, t):
    w, g = m(k, t, "wall_s"), m(k, t, "peak_gb")
    if w is None: return "not run (too slow)"
    return (f"{w:.0f} s" if w >= 100 else f"{w:.1f} s") + f", {g:.1f} GB"
H = "| toki | compact | parity-toki | parity-compact | HF #1974 |"
tabs = {}
def table(name, axis, vals, labels, extra=None):
    out = [f"| {name} {H}" + (" parity MAE plain → parity-aware |" if extra else ""), "|---|---|---|---|---|---|" + ("---|" if extra else "")]
    for v, l in zip(vals, labels):
        k = key(**{axis: v}); bold = str(v) == DEF[axis]
        row = f"| {'**'+l+'**' if bold else l} | " + " | ".join(cell(k, t) for t in T) + " |"
        if extra: row += f" {m(k,'t2501','mae'):.3f} → {m(k,'p2501','mae'):.3f} |"
        out.append(row)
    tabs[name] = out
table("languages", "nlang", [1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
table("threads", "threads", [1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
table("vocab", "vocab", [32768, 65536, 131072, 262144], ["32k", "64k", "128k", "256k"], extra=True)
table("size", "size_mb", [100, 1000, 10000], ["100 MB", "1 GB", "10 GB"])
k = key()
print("DEFAULT", {t: (round(m(k, t, "wall_s"), 1), round(m(k, t, "peak_gb"), 2), m(k, t, "mae")) for t in T})
for n in [1, 32]: print("h1974 nlang", n, m(key(nlang=n), "h1974", "wall_s"))
for th in [1, 16]: print("h1974 thr", th, m(key(threads=th), "h1974", "wall_s"))
print("10GB", [m(key(size_mb=10000), t, "wall_s") for t in T[:4]])
print("max ours over nlang", max(m(key(nlang=n), t, "wall_s") for n in [1,2,4,8,16,32] for t in T[:4]))
for n, l in tabs.items(): print("\n".join(l)); print()
if "--write" in sys.argv:
    L = open("README.md").read().split("\n")
    for n, new in tabs.items():
        i = next(i for i, x in enumerate(L) if x.startswith(f"| {n} | toki"))
        j = i
        while j < len(L) and L[j].startswith("|"): j += 1
        L[i:j] = new
    open("README.md", "w").write("\n".join(L))

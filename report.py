"""report.py <results_dir>: tables (results_dir/TABLES.md) and figures (results_dir/fig_*.png) from results.tsv.

Every cell is the mean of the repeats that finished. "not run" = left out of the grid (HF #1974 at 10 GB, too
slow); TIMEOUT / FAIL = the run hit its own timeout or failed. Parity: MAE of FLORES+ devtest token counts per
language vs their mean (0 = uniform).
"""
import collections, csv, os, sys
import grid

res = sys.argv[1]
import glob
rows = [r for f in sorted(glob.glob(f"{res}/**/results.tsv", recursive=True)) for r in csv.DictReader(open(f), delimiter="\t")]
NAMES = {"compact": "compact (#2541)", "t2501": "#2501-based", "pcompact": "parity-compact", "p2501": "parity-2501",
         "h1974": "HF #1974 (Rust)", "h1974py": "HF #1974 (Python 0.23.3)"}
KEYS = ["size_mb", "threads", "pretok", "vocab", "norm", "nlang"]
cell = collections.defaultdict(list)
status = {}
for r in rows:
    k = (r["axis"],) + tuple(r[x] for x in KEYS) + (r["trainer"],)
    if r["status"] == "ok":
        cell[k].append(r)
    else:
        status.setdefault(k, r["status"])


def get(axis, s, t, field):
    k = (axis,) + tuple(str(s[x]) for x in KEYS) + (t,)
    if (t, axis, s.get(axis)) in grid.SKIP:
        return "not run"
    v = [float(r[field]) for r in cell.get(k, []) if r[field] not in ("-", "")]
    if not v:
        return status.get(k, "")
    m = sum(v) / len(v)
    return f"{m:.4f}" if field in ("mae", "mse") else f"{m:.1f}" if field == "wall_s" else f"{m:.2f}"


def label(axis, s):
    if axis == "default":
        return "default (1 GB, 8 langs, 8 thr, bytelevel, 131072, none)"
    v = s[axis]
    return {"size_mb": f"{v / 1000:g} GB", "nlang": f"{v} languages", "threads": f"{v} threads"}.get(axis, str(v))


out = ["# toki-multilingual results", "", __doc__.split("\n\n", 1)[1].strip(), ""]
for field, title in [("wall_s", "Training time, s (wall, whole process)"), ("peak_gb", "Peak memory, GB"),
                     ("mae", "Parity MAE vs uniform (FLORES+ devtest)"), ("mse", "Parity MSE vs uniform")]:
    out += [f"## {title}", "", "| setting | " + " | ".join(NAMES[t] for t in grid.TRAINERS) + " |",
            "|---|" + "---|" * len(grid.TRAINERS)]
    for axis, s in grid.settings():
        out.append(f"| {label(axis, s)} | " + " | ".join(get(axis, s, t, field) or "–" for t in grid.TRAINERS) + " |")
    out.append("")
# same merges? (parity trainers should agree with each other, plain ones with each other)
out += ["## Merges agree (md5 of merges.txt, default setting)", ""]
for t in grid.TRAINERS:
    k = ("default",) + tuple(str(grid.DEFAULT[x]) for x in KEYS) + (t,)
    out.append(f"- {NAMES[t]}: {', '.join(sorted({r['merges_md5'] for r in cell.get(k, [])})) or '–'}")
open(f"{res}/TABLES.md", "w").write("\n".join(out) + "\n")

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
except ImportError:
    sys.exit(0)
for axis, xs, xl in [("nlang", [1, 4, 8, 16, 32], "languages"), ("threads", [2, 4, 8, 16], "threads"),
                     ("size_mb", [100, 1000, 10000], "MB of text"), ("vocab", [32768, 65536, 131072, 262144], "vocab")]:
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for field, ax, yl in [("wall_s", axs[0], "time, s"), ("peak_gb", axs[1], "peak memory, GB"), ("mae", axs[2], "parity MAE")]:
        for t in grid.TRAINERS:
            px, py = [], []
            for x in xs:
                s = dict(grid.DEFAULT); s[axis] = x
                a = "default" if x == grid.DEFAULT[axis] else axis
                v = get(a, s, t, field)
                try: py.append(float(v)); px.append(x)
                except ValueError: pass
            if px: ax.plot(px, py, marker="o", label=NAMES[t])
        ax.set_xscale("log", base=2 if axis != "size_mb" else 10); ax.set_xlabel(xl); ax.set_ylabel(yl)
        if field == "wall_s": ax.set_yscale("log")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{res}/fig_{axis}.png", dpi=130); plt.close(fig)

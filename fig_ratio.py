"""fig_ratio.py <results_dir> <main_vs_pr2501_matrix.csv>: time ratios between trainers, one dot per setting."""
import collections, csv, glob, statistics, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

res, yk = sys.argv[1], sys.argv[2]
KEYS = ["axis", "size_mb", "threads", "vocab", "nlang"]
t = collections.defaultdict(dict)
for f in sorted(glob.glob(f"{res}/**/*.tsv", recursive=True)):
    for r in csv.DictReader(open(f), delimiter="\t"):
        if r.get("status") == "ok":
            t[tuple(r[k] for k in KEYS)][r["trainer"]] = float(r["wall_s"])
def lab(k):
    a, s, th, v, n = k
    return {"default": "default", "size_mb": f"{int(s)/1000:g} GB", "threads": f"{th} thr",
            "vocab": f"vocab {int(v)//1024}k", "nlang": f"{n} langs"}[a]
pairs = [("parity-2501 / #2501-based", "p2501", "t2501"), ("parity-compact / compact", "pcompact", "compact"),
         ("HF #1974 / parity-2501", "h1974", "p2501")]
rows = []
for name, a, b in pairs:
    rows.append((name, [(lab(k), k[0], d[a] / d[b]) for k, d in t.items() if a in d and b in d]))
m = {}
for r in csv.DictReader(open(yk)):
    m.setdefault(r["case"], {})[r["arm"]] = float(r["median_pipeline_seconds"])
rows.append(("HF main / #2501 (toki, 0.5 GB)", [(c, "toki", d["baseline"] / d["pr2501"]) for c, d in m.items()]))

import statistics as S
tk = collections.defaultdict(lambda: collections.defaultdict(list))
for r in csv.DictReader(open(sys.argv[3]), delimiter="\t"):
    if r["task"] == "train":
        tk[tuple(r[k] for k in ("axis", "dataset", "size", "threads", "pretok", "vocab", "norm"))][r["impl"]].append(float(r["wall_s"]))
po = [S.median(d["pr2501"]) / S.median(d["ours"]) for d in tk.values() if "pr2501" in d and "ours" in d]
mp = [p[2] for p in rows[-1][1]]
est = (min(mp) * min(po), S.median(mp) * S.median(po), max(mp) * max(po))

COL = {"default": "#222222", "threads": "#1f77b4", "vocab": "#2ca02c", "size_mb": "#d62728", "nlang": "#9467bd", "toki": "#ff7f0e"}
fig, ax = plt.subplots(figsize=(10, 6))
out = ["| ratio | min | median | max | settings |", "|---|---|---|---|---|"]
for i, (name, pts) in enumerate(rows):
    y = len(rows) - 1 - i
    v = [p[2] for p in pts]; med = statistics.median(v)
    ax.plot([min(v), max(v)], [y, y], color="#999", lw=6, alpha=0.35, solid_capstyle="round")
    ax.plot([med, med], [y - 0.28, y + 0.28], color="k", lw=2.5)
    ax.text(max(v) * 1.08, y, f"median {med:.2f}×", va="center", fontsize=9)
    for j, (l, ax_, r) in enumerate(sorted(pts, key=lambda p: p[2])):
        ax.scatter(r, y + (0.12 if j % 2 else -0.12), color=COL[ax_], s=28, zorder=3, edgecolor="white", lw=0.5)
    out.append(f"| {name} | {min(v):.2f}× | {med:.2f}× | {max(v):.2f}× | {len(v)} |")
y = -1
ax.barh(y, est[2] - est[0], left=est[0], height=0.35, color="none", edgecolor="#ff7f0e", hatch="///", lw=1)
ax.plot([est[1], est[1]], [y - 0.28, y + 0.28], color="k", lw=2.5, ls=":")
ax.text(est[2] * 1.08, y, f"est. median {est[1]:.1f}×", va="center", fontsize=9)
out.append(f"| HF main / toki (estimate) | {est[0]:.2f}× | {est[1]:.2f}× | {est[2]:.2f}× | HF main/#2501 × #2501/toki ({len(po)}) |")
rows.append(("HF main / toki (estimate)", []))
ax.set_ylim(-1.6, len(rows) - 1.4)
ax.set_yticks(range(len(rows) - 1)); ax.set_yticklabels([r[0] for r in rows[:-1]][::-1])
ax.set_yticks(list(range(-1, len(rows) - 1))); ax.set_yticklabels(["HF main / toki\n(estimate, no runs)"] + [r[0] for r in rows[:-1]][::-1])
if 0: ax.set_yticklabels([r[0] for r in rows][::-1])
ax.set_xscale("log"); ax.axvline(1, color="#bbb", ls="--", lw=1)
ax.set_xlabel("time ratio (×, log scale): how many times slower the first trainer is")
ax.set_xlim(0.8, 300); ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200]); ax.set_xticklabels(["1×", "2×", "5×", "10×", "20×", "50×", "100×", "200×"]); ax.grid(axis="x", alpha=0.3, which="both")
for k, c in COL.items():
    ax.scatter([], [], color=c, label={"size_mb": "size", "nlang": "languages", "toki": "toki samples (code, en, zh, zh-ws)"}.get(k, k))
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=6, frameon=False)
fig.tight_layout(); fig.savefig(f"{res}/fig_ratio.png", dpi=140)
print("\n".join(out))
for name, pts in rows[:-1]:
    print(name, ", ".join(f"{l} {r:.2f}" for l, _, r in sorted(pts, key=lambda p: p[2])))

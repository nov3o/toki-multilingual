"""The benchmark grid: the default setting, then one axis at a time (as in the toki benchmark), plus the language axis.

Default: 1 GB in total, 8 languages (equal bytes each), 8 threads, GPT-2 byte-level, vocab 131072, no normalizer.
  python3 grid.py list        -> one line per run: axis size_mb threads pretok vocab norm nlang trainer rep
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = dict(size_mb=1000, threads=8, pretok="bytelevel", vocab=131072, norm="none", nlang=8)
AXES = {
    "threads": [2, 4, 16],
    "vocab": [32768, 65536, 262144],
    "pretok": ["llama3", "gpt4o", "whitespace", "whitespace_split", "metaspace", "bert", "punctuation", "digits",
               "unicode_scripts", "char_delimiter"],
    "norm": ["nfc", "nfd", "nfkc", "nfkd", "lowercase", "strip_accents", "nfkc_lowercase", "replace", "bert"],
    "size_mb": [100, 10000],
    "nlang": [1, 4, 16, 32],
}
# trainer -> (build, kind); h1974py is HF #1974 through the released Python package (tokenizers 0.23.3)
TRAINERS = {
    "compact": ("pc", "plain"), "t2501": ("p2501", "plain"),
    "pcompact": ("pc", "parity"), "p2501": ("p2501", "parity"),
    "h1974": ("hfmain", "parity"), "h1974py": ("py023", "parity"),
}
REPS = {"h1974": 1, "h1974py": 1}          # everything else twice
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
            if (t, axis, s.get(axis)) in SKIP:
                continue
            for r in range(1, REPS.get(t, 2) + 1):
                yield axis, s, t, r


def bytes_needed():
    need = {}
    codes = [r[0] for r in langs()]
    for _, s in settings():
        for c in codes[: s["nlang"]]:
            need[c] = max(need.get(c, 0), s["size_mb"] * 10**6 // s["nlang"])
    return need


if __name__ == "__main__":
    if sys.argv[1] == "list":
        for axis, s, t, r in runs():
            print(axis, s["size_mb"], s["threads"], s["pretok"], s["vocab"], s["norm"], s["nlang"], t, r)
    elif sys.argv[1] == "need":
        n = bytes_needed(); print(n, sum(n.values()) / 1e9, "GB")

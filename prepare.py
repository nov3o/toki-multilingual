"""prepare.py <data_dir> <flores_dir>: per-language training text and the FLORES+ dev / devtest sentences.

Training text: FineWeb-2 (HuggingFaceFW/fineweb-2, data/<source>/train), English from FineWeb (sample/10BT).
Each language gets as many bytes as the largest setting that uses it needs (grid.py: size / N languages), written
to <data_dir>/text/<code>.txt, documents as they are, one after another, each ending with '\n'. Parquet shards are
downloaded one at a time and deleted after use.
FLORES+ (openlanguagedata/flores_plus, gated): <flores_dir> holds dev_<flores>.jsonl and devtest_<flores>.jsonl;
written to <data_dir>/flores/{dev,devtest}/<code>.txt, one sentence per line.
"""
import json, os, sys
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files
import grid

data, flores = sys.argv[1], sys.argv[2]
os.makedirs(f"{data}/text", exist_ok=True)
langs = grid.langs()
need = grid.bytes_needed()
for code, src, fl in langs:
    for split in ("dev", "devtest"):
        os.makedirs(f"{data}/flores/{split}", exist_ok=True)
        with open(f"{flores}/{split}_{fl}.jsonl") as f, open(f"{data}/flores/{split}/{code}.txt", "w") as g:
            for line in f:
                g.write(json.loads(line)["text"].replace("\n", " ") + "\n")
    out = f"{data}/text/{code}.txt"
    want = need[code]
    if os.path.exists(out) and os.path.getsize(out) >= want:
        print(code, "have", os.path.getsize(out), flush=True); continue
    repo, prefix = ("HuggingFaceFW/fineweb", "sample/10BT/") if src == "fineweb" else ("HuggingFaceFW/fineweb-2", f"data/{src}/train/")
    shards = sorted(x for x in list_repo_files(repo, repo_type="dataset") if x.startswith(prefix) and x.endswith(".parquet"))
    n = 0
    with open(out + ".part", "wb") as g:
        for sh in shards:
            p = hf_hub_download(repo, sh, repo_type="dataset", cache_dir=f"{data}/hf_cache")
            for b in pq.ParquetFile(p).iter_batches(batch_size=4096, columns=["text"]):
                for t in b.column(0).to_pylist():
                    x = (t.rstrip("\n") + "\n").encode()
                    g.write(x); n += len(x)
                    if n >= want: break
                if n >= want: break
            os.remove(os.path.realpath(p))
            if n >= want: break
    os.rename(out + ".part", out)
    print(code, n, "bytes", "SHORT" if n < want else "", flush=True)
print("PREPARE_DONE")

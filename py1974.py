"""py1974.py <data_dir> <langs, comma-separated> <total bytes> <vocab> <pretok> <norm> <out_dir>

HF #1974 (parity-aware BPE) through the released Python package (tokenizers 0.23.3): ParityBpeTrainer with one
iterator of lines per language and FLORES+ dev as the dev set, same data and settings as tmbench. Threads:
RAYON_NUM_THREADS. Writes out_dir/merges.txt and out_dir/vocab.txt like tmbench. Prints feed_s=0 train_s=.
"""
import os, sys, time
from tokenizers import Tokenizer, models
from tokenizers.trainers import ParityBpeTrainer
import normalizers, pretokenizers

data, langs, total, vocab, pt, nm, out = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4]), *sys.argv[5:8]
os.makedirs(out, exist_ok=True)
per = total // len(langs)


def head(path, n):
    with open(path, "rb") as f:
        b = f.read(n); b += f.readline()
    return b.decode("utf-8", "replace")


t0 = time.time()
texts = [head(f"{data}/text/{c}.txt", per) for c in langs]
devs = [open(f"{data}/flores/dev/{c}.txt").read() for c in langs]
read_s = time.time() - t0
tok = Tokenizer(models.BPE() if pt in pretokenizers.BYTE_LEVEL else models.BPE(unk_token="[UNK]"))
tok.pre_tokenizer = pretokenizers.make(pt)
if (n := normalizers.make(nm)) is not None:
    tok.normalizer = n
tr = ParityBpeTrainer(num_merges=vocab, total_symbols=True)
t0 = time.time()
tr.train_from_iterator(tok, train_iterators=[t.splitlines(keepends=True) for t in texts],
                       dev_iterators=[d.splitlines(keepends=True) for d in devs])
train_s = time.time() - t0
tok.model.save(out)          # vocab.json + merges.txt
print(f"read_s={read_s:.3f} feed_s=0 train_s={train_s:.3f}")

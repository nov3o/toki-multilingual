"""parity_eval.py <data_dir> <run_dir> <pretok> <norm> <langs, comma-separated>

Parity of a trained vocab: encode FLORES+ devtest (the same sentences in every language) with the trained merges
(tokenizers 0.23.3, same normalizer / pre-tokenizer as training) and count tokens per language. With t_l the token
count of language l and m the mean over the N languages: MAE = mean |t_l / m - 1|, MSE = mean (t_l / m - 1)^2
(0 = every language takes the same number of tokens for the same content). Prints one JSON line.
"""
import json, os, sys
from tokenizers import Tokenizer, models
import normalizers, pretokenizers

data, run, pt, nm, langs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5].split(",")
if os.path.exists(f"{run}/vocab.json"):
    vocab = json.load(open(f"{run}/vocab.json"))
else:
    vocab = {}
    for l in open(f"{run}/vocab.txt", encoding="utf-8"):
        i, t = l.rstrip("\n").split("\t", 1); vocab[t] = int(i)
merges = []
for l in open(f"{run}/merges.txt", encoding="utf-8"):
    l = l.rstrip("\n")
    if l and not l.startswith("#version"):
        a, b = l.split(" "); merges.append((a, b))
byte = pt in pretokenizers.BYTE_LEVEL
if not byte and "[UNK]" not in vocab:
    vocab["[UNK]"] = len(vocab)
tok = Tokenizer(models.BPE(vocab, merges, unk_token=None if byte else "[UNK]", ignore_merges=False))
tok.pre_tokenizer = pretokenizers.make(pt)
if (n := normalizers.make(nm)) is not None:
    tok.normalizer = n
counts = {}
for c in langs:
    lines = open(f"{data}/flores/devtest/{c}.txt", encoding="utf-8").read().splitlines()
    counts[c] = sum(len(e.ids) for e in tok.encode_batch(lines, add_special_tokens=False))
m = sum(counts.values()) / len(counts)
dev = [counts[c] / m - 1 for c in langs]
print(json.dumps(dict(tokens=counts, mae=sum(abs(x) for x in dev) / len(dev), mse=sum(x * x for x in dev) / len(dev),
                      vocab=len(vocab), merges=len(merges))))

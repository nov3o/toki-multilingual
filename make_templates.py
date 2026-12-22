"""make_templates.py <dir>: one tokenizer.json per (pre-tokenizer, normalizer) of the grid, with an empty BPE model.
tmbench takes the normalizer and pre-tokenizer from it (byte-level ones get the 256-byte alphabet there)."""
import os, sys
from tokenizers import Tokenizer, models
import grid, normalizers, pretokenizers

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for _, s in grid.settings():
    pt, nm = s["pretok"], s["norm"]
    tok = Tokenizer(models.BPE() if pt in pretokenizers.BYTE_LEVEL else models.BPE(vocab={"[UNK]": 0}, merges=[], unk_token="[UNK]"))
    tok.pre_tokenizer = pretokenizers.make(pt)
    if (n := normalizers.make(nm)) is not None:
        tok.normalizer = n
    tok.save(f"{out}/{pt}_{nm}.json")

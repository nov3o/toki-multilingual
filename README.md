# toki-multilingual

A multilingual benchmark of BPE trainers: training time, peak memory and parity (how evenly a vocab tokenizes the
same content in different languages), with the number of languages as a new axis next to the settings of the
[toki](https://github.com/nov3o/toki) benchmark.

Results (22 December 2026, Xeon Gold 6240, one run per setting): [results/r1/TABLES.md](results/r1/TABLES.md), figures in
[results/r1](results/r1). At the default setting (1 GB, 8 languages, 8 threads, vocab 131072) the parity trainers
give identical merges and parity (MAE 0.011 vs 0.088 for plain BPE); time and peak memory:

| trainer | wall, s | peak, GB |
|---|---|---|
| compact | 51 | 6.6 |
| #2501-based | 29 | 4.0 |
| parity-compact | 90 | 7.7 |
| parity-2501 | 45 | 5.1 |
| HF #1974 (Rust) | 1192 | 42.6 |
| HF #1974 (Python 0.23.3) | 1083 | 46.9 |

parity-2501 is 27x faster than HF #1974 with 8x less memory; #1974 does not get faster with more threads (960 s on
1 thread, 1073 s on 16). Wall time includes reading the text from network storage and pre-tokenization; the jobs
ran side by side on shared nodes, so expect a few seconds of noise on the short runs.

## Trainers

| name | what | source |
|---|---|---|
| compact | plain BPE, compact trainer | [huggingface/tokenizers#2541](https://github.com/huggingface/tokenizers/pull/2541), branch `parity-compact` of nov3o/tokenizers |
| #2501-based | plain BPE on the #2501 engine | branch `parity-2501` of nov3o/tokenizers |
| parity-compact | parity-aware BPE on the compact trainer's engine | branch `parity-compact` |
| parity-2501 | parity-aware BPE on the #2501 engine | branch `parity-2501` |
| HF #1974 (Rust) | parity-aware BPE as merged in HF main ([#1974](https://github.com/huggingface/tokenizers/pull/1974)) | HF main |
| HF #1974 (Python) | the same, through the released Python package `tokenizers` 0.23.3 | PyPI |

Parity-aware BPE: Foroutan, Meister et al., [Parity-Aware Byte-Pair Encoding](https://arxiv.org/abs/2508.04796):
each merge goes to the language that is currently compressed worst on a parallel dev set.

HF `tokenizers` 1.0 has no Python training API, so the Python axis exists only for HF #1974 (0.23.3).

## Settings

Default: 1 GB of text in total, 8 languages with equal bytes each, 8 threads, GPT-2 byte-level pre-tokenizer, vocab
131072, no normalizer. Then one axis at a time (`grid.py`): threads 1 / 2 / 4 / 16; vocab 32k / 64k / 256k; size
100 MB / 10 GB; languages 1 / 4 / 16 / 32. HF #1974 is not run at 10 GB (too slow; shown as "not run"); its
Python version runs at the default setting only.

Languages (`langs.tsv`), in this order (N languages = the first N): en, zh, es, fr, de, ru, ja, pt, it, ar, ko, hi,
nl, pl, tr, vi, id, fa, uk, sv, cs, th, el, he, ro, hu, da, fi, bn, no, bg, ms. `TM_LANGS=code,code,...` overrides it.

Data: [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), English from
[FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) (FineWeb-2 has no English). Dev set of the
parity-aware trainers: [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) `dev`.

## Metrics

- time: wall time of the whole training process (`tm.py`), and the trainer's own feed + train time;
- peak memory: peak RSS;
- parity: encode FLORES+ `devtest` (1012 sentences, the same in every language) with the trained vocab; with t_l the
  token count of language l and m their mean, MAE = mean |t_l / m − 1| and MSE = mean (t_l / m − 1)², so 0 means
  every language takes the same number of tokens (uniform).

Merges are checked to be identical between the parity trainers and between the plain trainers (md5 in the tables).

## Run

```bash
python3 prepare.py <data> <flores jsonl dir>   # per-language text + FLORES+
driver/                                       # tmbench, built against each tokenizers checkout (Cargo.toml.in)
bash job.sh <overall timeout> <results dir>   # the whole grid under guard.sh (hard timeout, stale-log kill)
python3 report.py <results dir>               # TABLES.md and figures
```

Every run is pinned to exactly <threads> cores and has its own timeout; a run that times out is recorded as
TIMEOUT, not retried.

Compute: EPFL RCP cluster (one CPU job).

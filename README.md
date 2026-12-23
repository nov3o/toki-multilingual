# toki-multilingual

BPE training on many languages at once: plain and **parity-aware** BPE, time, peak memory and parity (how evenly the
vocab tokenizes the same content in each language). Same settings as the [toki](https://github.com/nov3o/toki)
benchmark, plus a new axis: the number of languages.

**toki** here is toki's trainer, which is built on Yikai Liao's parallel BPE trainer,
[huggingface/tokenizers#2501](https://github.com/huggingface/tokenizers/pull/2501); parity-toki adds parity-aware
BPE on top of it.

**At the default setting (1 GB, 8 languages, 8 threads, vocab 131 072):** our parity-aware trainer on toki's engine
(parity-toki) trains in **41 s with 5.1 GB**. HF `main`'s parity-aware trainer
([#1974](https://github.com/huggingface/tokenizers/pull/1974)) takes **1279 s and 42.6 GB** for the **same merges**.
That makes parity-toki **31× faster with 8× less memory**.

Parity-compact is proposed to Hugging Face as [huggingface/tokenizers#2921](https://github.com/huggingface/tokenizers/pull/2921)
(16× faster than #1974, on top of the compact trainer, [#2541](https://github.com/huggingface/tokenizers/pull/2541)).

| trainer | kind | time, s | peak memory, GB | parity MAE |
|---|---|---|---|---|
| toki | plain | **24** | **4.0** | 0.088 |
| compact ([#2541](https://github.com/huggingface/tokenizers/pull/2541)) | plain | 36 | 6.6 | 0.088 |
| **parity-toki** | parity-aware | **41** | **5.1** | **0.011** |
| parity-compact | parity-aware | 78 | 7.6 | **0.011** |
| HF #1974 (`main`) | parity-aware | 1279 | 42.6 | **0.011** |

- **Same output.** In every setting, all parity-aware trainers learn identical merges. The two plain trainers also
  match each other.
- **Parity works.** On parallel text (FLORES+), plain BPE gives the 8 languages token counts 8.8% off their mean on
  average. Parity-aware BPE brings that to 1.1%. At 32 languages: 20.5% → 7.4%.
- **#1974 does not scale.** It doesn't get faster with threads: 1262 s on 1 thread, 987 s on 16. Its time grows
  with every language: 107 s for 1 language, 2423 s for 32. Ours stay under 130 s at any language count.
- **10 GB:** our trainers take 4–9 minutes. #1974 wasn't run at 10 GB (too slow).

![languages](results/all/fig_nlang.png)

## Results

Every number is the **median of 3 runs**. Each table changes **one** axis of the default and keeps the rest. Time is wall time of the
whole process, including reading the text and pre-tokenization. Full tables, MSE included:
[results/all/TABLES.md](results/all/TABLES.md); raw runs: `results/r1/job*.tsv` (run 1), `results/r23/job*.tsv` (runs 2 and 3).

#### Languages (1 GB in total, equal bytes per language)

N languages = the first N of the list below, so 2 = English + Chinese (500 MB each). Chinese has no spaces, so its
pre-tokens are long and mostly unique: that is why 2 languages costs more time and memory than 8.

| languages | toki | compact | parity-toki | parity-compact | HF #1974 |
|---|---|---|---|---|---|
| 1 | 10.3 s, 1.9 GB | 14.7 s, 1.9 GB | 15.4 s, 1.9 GB | 19.1 s, 1.9 GB | 107 s, 3.6 GB |
| 2 | 29.9 s, 5.6 GB | 47.6 s, 8.2 GB | 54.8 s, 6.1 GB | 126 s, 9.7 GB | 1242 s, 59.8 GB |
| 4 | 19.8 s, 3.3 GB | 32.3 s, 4.7 GB | 33.2 s, 3.9 GB | 54.5 s, 5.3 GB | 482 s, 28.9 GB |
| **8** | 23.9 s, 4.0 GB | 36.0 s, 6.6 GB | 41.2 s, 5.1 GB | 78.3 s, 7.6 GB | 1279 s, 42.6 GB |
| 16 | 21.7 s, 3.5 GB | 32.1 s, 5.2 GB | 37.7 s, 4.4 GB | 68.2 s, 6.8 GB | 1387 s, 32.8 GB |
| 32 | 21.9 s, 3.4 GB | 30.7 s, 4.8 GB | 39.5 s, 4.0 GB | 60.3 s, 6.6 GB | 2423 s, 29.0 GB |

| languages | parity MAE, plain | parity MAE, parity-aware (all three) |
|---|---|---|
| 1 | 0 | 0 |
| 2 | 0.070 | **0.008** |
| 4 | 0.122 | **0.025** |
| 8 | 0.088 | **0.011** |
| 16 | 0.176 | **0.142** (Hindi, see below) |
| 32 | 0.205 | **0.074** |

**Hindi and Bengali** stay at about 2× the mean token count even with parity-aware BPE (Hindi 2.14× at 16
languages; Bengali 1.66× and Hindi 1.52× at 32). The GPT-2 regex keeps letters together with `\p{L}+`, and their vowel
signs and virama are combining marks (`Mn`/`Mc`), not letters, so a word is cut into small pieces at almost every
vowel sign and no merge can join them. This limits every trainer equally. The other languages end at 0.92–0.99× the mean, English lower (0.74× at 16, 0.54× at 32).

#### Threads

| threads | toki | compact | parity-toki | parity-compact | HF #1974 |
|---|---|---|---|---|---|
| 1 | 92.6 s, 4.2 GB | 108 s, 6.4 GB | 96.7 s, 4.8 GB | 144 s, 7.5 GB | 1262 s, 42.2 GB |
| 2 | 56.0 s, 4.0 GB | 75.8 s, 6.5 GB | 75.0 s, 4.8 GB | 128 s, 7.5 GB | 1337 s, 42.3 GB |
| 4 | 41.8 s, 3.9 GB | 45.7 s, 6.5 GB | 50.3 s, 4.9 GB | 94.7 s, 7.5 GB | 1118 s, 42.4 GB |
| **8** | 23.9 s, 4.0 GB | 36.0 s, 6.6 GB | 41.2 s, 5.1 GB | 78.3 s, 7.6 GB | 1279 s, 42.6 GB |
| 16 | 16.8 s, 4.1 GB | 33.5 s, 6.7 GB | 38.3 s, 5.5 GB | 66.9 s, 7.8 GB | 987 s, 43.0 GB |

![threads](results/all/fig_threads.png)

#### Vocab

| vocab | toki | compact | parity-toki | parity-compact | HF #1974 | parity MAE plain → parity-aware |
|---|---|---|---|---|---|---|
| 32k | 23.8 s, 3.4 GB | 31.3 s, 5.8 GB | 35.8 s, 4.3 GB | 72.7 s, 7.4 GB | 743 s, 41.8 GB | 0.094 → 0.008 |
| 64k | 22.4 s, 3.9 GB | 31.5 s, 6.1 GB | 41.3 s, 4.8 GB | 81.2 s, 7.5 GB | 807 s, 42.6 GB | 0.090 → 0.008 |
| **128k** | 23.9 s, 4.0 GB | 36.0 s, 6.6 GB | 41.2 s, 5.1 GB | 78.3 s, 7.6 GB | 1279 s, 42.6 GB | 0.088 → 0.011 |
| 256k | 31.6 s, 4.1 GB | 45.3 s, 7.1 GB | 55.6 s, 5.2 GB | 82.1 s, 8.2 GB | 1161 s, 43.3 GB | 0.088 → 0.026 |

#### Size

| size | toki | compact | parity-toki | parity-compact | HF #1974 |
|---|---|---|---|---|---|
| 100 MB | 4.2 s, 0.9 GB | 6.2 s, 1.2 GB | 10.5 s, 1.0 GB | 19.9 s, 1.5 GB | 245 s, 6.1 GB |
| **1 GB** | 23.9 s, 4.0 GB | 36.0 s, 6.6 GB | 41.2 s, 5.1 GB | 78.3 s, 7.6 GB | 1279 s, 42.6 GB |
| 10 GB | 247 s, 31.7 GB | 345 s, 50.3 GB | 349 s, 37.0 GB | 549 s, 65.8 GB | not run (too slow) |

**Noise:** every setting ran 3 times on shared nodes, reading the text from network storage; the tables show the
median. Memory varies by under 3% between runs. Time varies more on short runs: the first pass (10 jobs side by side)
was 10–20% slower than the other two (6 jobs), so the median usually comes from runs 2 and 3. The learned merges are
identical in all 3 runs of every setting.

## How many times slower

![time ratios](results/all/fig_ratio.png)

Time of one trainer divided by another's in the same setting, median of 3 runs each, one dot per setting (colour = which axis was changed);
grey bar = min to max, black tick = median.

| ratio | min | median | max | settings |
|---|---|---|---|---|
| parity-toki / toki | 1.04× | 1.72× | 2.49× | 15 |
| parity-compact / compact | 1.30× | 2.00× | 3.19× | 15 |
| HF #1974 / parity-toki | 6.96× | 21.53× | 61.41× | 14 (no 10 GB) |
| HF `main` / toki (**estimate, not run**) | 3.82× | 21.84× | 88.86× | HF `main`/#2501 (4 samples) × #2501/toki ([toki](https://github.com/nov3o/toki), 108 settings): min×min, median×median, max×max |

Parity-aware training costs 1.0–3.2× the plain trainer it is built on. HF #1974 is 7–61× slower than parity-toki and
the gap grows with the number of languages.
The hatched bar is not measured: HF `main` vs toki's trainer was never run head to head, so it chains the two
comparisons that were, and the range is wide.

## Trainers

| name | what | code |
|---|---|---|
| toki | plain BPE: [toki](https://github.com/nov3o/toki)'s trainer, built on PR [#2501](https://github.com/huggingface/tokenizers/pull/2501)'s engine | branch [`parity-2501`](https://github.com/nov3o/tokenizers/tree/parity-2501) |
| compact | plain BPE, compact trainer | [huggingface/tokenizers#2541](https://github.com/huggingface/tokenizers/pull/2541); branch [`parity-compact`](https://github.com/nov3o/tokenizers/tree/parity-compact) |
| parity-toki | parity-aware BPE on toki's engine | branch [`parity-2501`](https://github.com/nov3o/tokenizers/tree/parity-2501) |
| parity-compact | parity-aware BPE on the compact trainer's engine | **proposed upstream:** [huggingface/tokenizers#2921](https://github.com/huggingface/tokenizers/pull/2921); branch [`parity-compact`](https://github.com/nov3o/tokenizers/tree/parity-compact) |
| HF #1974 | parity-aware BPE as merged in HF `main` | [huggingface/tokenizers#1974](https://github.com/huggingface/tokenizers/pull/1974) |

Parity-aware BPE: Foroutan, Meister et al.,
[Parity-Aware Byte-Pair Encoding: Improving Cross-lingual Fairness in Tokenization](https://arxiv.org/abs/2508.04796).
Each merge goes to the language that is currently compressed worst on a parallel dev set.

All runs are from Rust: one driver ([`driver/`](driver)) built against each `tokenizers` checkout. HF `tokenizers`
1.0 has no Python training API yet.

## Setup

- **Default:** 1 GB of text in total, 8 languages with equal bytes each, 8 threads, GPT-2 byte-level pre-tokenizer,
  vocab 131 072, no normalizer. Then one axis at a time ([`grid.py`](grid.py)): threads 1 / 2 / 4 / 16, vocab
  32k / 64k / 256k, size 100 MB / 10 GB, languages 1 / 4 / 16 / 32.
- **Languages** ([`langs.tsv`](langs.tsv)), N languages = the first N: en, zh, es, fr, de, ru, ja, pt, it, ar, ko,
  hi, nl, pl, tr, vi, id, fa, uk, sv, cs, th, el, he, ro, hu, da, fi, bn, no, bg, ms.
- **Data:** [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), English from
  [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb). Dev set of the parity-aware trainers:
  [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) `dev`.
- **Parity:** encode FLORES+ `devtest` (1012 sentences, the same in every language) with the trained vocab. With
  t_l the token count of language l and m their mean: MAE = mean |t_l / m − 1|, MSE = mean (t_l / m − 1)². 0 means
  every language takes the same number of tokens.
- **Memory:** peak RSS of the process.
- **Hardware:** EPFL RCP cluster, Intel Xeon Gold 6240, 10 CPU jobs in parallel. Every run is pinned to exactly
  <threads> cores and has its own timeout.

## Run

```bash
python3 prepare.py <data> <flores jsonl dir>   # per-language text + FLORES+
# driver/: fill @HF@ in Cargo.toml.in with a tokenizers checkout, cargo build --release
./submit.sh <commit> <name>                    # 10 runai CPU jobs, longest runs first (grid.py shard)
python3 report.py <results dir>               # TABLES.md and figures
```

## Acknowledgements

toki's trainer, and so toki and parity-toki here, is built on Yikai Liao's
[PR #2501](https://github.com/huggingface/tokenizers/pull/2501). Parity-aware BPE is from Foroutan, Meister, Paul and
Niklaus ([arXiv 2508.04796](https://arxiv.org/abs/2508.04796)); HF #1974 is Clara Meister's implementation.

The experiments ran on the EPFL RCP cluster. Thanks to EPFL RCP for the compute.

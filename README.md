# toki-multilingual

BPE training on many languages at once: plain and **parity-aware** BPE, time, peak memory and parity (how evenly the
vocab tokenizes the same content in each language). Same settings as the [toki](https://github.com/nov3o/toki)
benchmark, plus a new axis: the number of languages.

**toki** here is toki's trainer, which is built on Yikai Liao's parallel BPE trainer,
[huggingface/tokenizers#2501](https://github.com/huggingface/tokenizers/pull/2501); parity-toki adds parity-aware
BPE on top of it.

**At the default setting (1 GB, 8 languages, 8 threads, vocab 131 072):** our parity-aware trainer on toki's engine
(parity-toki) trains in **45 s with 5.1 GB**. HF `main`'s parity-aware trainer
([#1974](https://github.com/huggingface/tokenizers/pull/1974)) takes **1192 s and 42.6 GB** for the **same merges**.
That makes parity-toki **27× faster with 8× less memory**.

| trainer | kind | time, s | peak memory, GB | parity MAE |
|---|---|---|---|---|
| toki | plain | **29** | **4.0** | 0.088 |
| compact ([#2541](https://github.com/huggingface/tokenizers/pull/2541)) | plain | 51 | 6.6 | 0.088 |
| **parity-toki** | parity-aware | **45** | **5.1** | **0.011** |
| parity-compact | parity-aware | 90 | 7.7 | **0.011** |
| HF #1974 (`main`) | parity-aware | 1192 | 42.6 | **0.011** |

- **Same output.** In every setting, all parity-aware trainers learn identical merges. The two plain trainers also
  match each other.
- **Parity works.** On parallel text (FLORES+), plain BPE gives the 8 languages token counts 8.8% off their mean on
  average. Parity-aware BPE brings that to 1.1%. At 32 languages: 20.5% → 7.4%.
- **#1974 does not scale.** It doesn't get faster with threads: 960 s on 1 thread, 1073 s on 16. Its time grows
  with every language: 107 s for 1 language, 1985 s for 32. Ours stay under 90 s at any language count.
- **10 GB:** our trainers take 4–9 minutes. #1974 wasn't run at 10 GB (too slow).

![languages](results/r1/fig_nlang.png)

## Results

One run per setting. Each table changes **one** axis of the default and keeps the rest. Time is wall time of the
whole process, including reading the text and pre-tokenization. Full tables, MSE included:
[results/r1/TABLES.md](results/r1/TABLES.md); raw runs: `results/r1/job*.tsv`.

#### Languages (1 GB in total, equal bytes per language)

N languages = the first N of the list below, so 2 = English + Chinese (500 MB each). Chinese has no spaces, so its
pre-tokens are long and mostly unique: that is why 2 languages costs more time and memory than 8.

| languages | toki | compact | parity-toki | parity-compact | HF #1974 |
|---|---|---|---|---|---|
| 1 | 10.4 s, 1.9 GB | 15.7 s, 1.9 GB | 25.0 s, 1.9 GB | 23.0 s, 1.9 GB | 107 s, 3.6 GB |
| 2 | 39.9 s, 5.5 GB | 69.0 s, 8.3 GB | 64.2 s, 6.1 GB | 126.4 s, 9.9 GB | 1316 s, 60.2 GB |
| 4 | 25.7 s, 3.3 GB | 40.5 s, 4.7 GB | 33.2 s, 3.9 GB | 76.3 s, 5.3 GB | 465 s, 28.9 GB |
| **8** | 28.8 s, 4.0 GB | 51.2 s, 6.6 GB | 44.7 s, 5.1 GB | 89.5 s, 7.7 GB | 1192 s, 42.6 GB |
| 16 | 23.8 s, 3.5 GB | 32.1 s, 5.2 GB | 49.5 s, 4.4 GB | 80.3 s, 6.9 GB | 1538 s, 32.8 GB |
| 32 | 28.0 s, 3.5 GB | 46.5 s, 4.8 GB | 39.5 s, 4.0 GB | 66.9 s, 6.6 GB | 1985 s, 29.0 GB |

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
| 1 | 92.6 s, 4.2 GB | 117.9 s, 6.4 GB | 102.1 s, 4.8 GB | 155.0 s, 7.5 GB | 960 s, 42.3 GB |
| 2 | 71.7 s, 4.0 GB | 75.8 s, 6.5 GB | 84.2 s, 4.9 GB | 153.5 s, 7.5 GB | 1342 s, 42.4 GB |
| 4 | 43.5 s, 4.0 GB | 53.2 s, 6.5 GB | 76.3 s, 4.9 GB | 102.7 s, 7.4 GB | 1056 s, 42.3 GB |
| **8** | 28.8 s, 4.0 GB | 51.2 s, 6.6 GB | 44.7 s, 5.1 GB | 89.5 s, 7.7 GB | 1192 s, 42.6 GB |
| 16 | 17.8 s, 4.1 GB | 43.1 s, 6.7 GB | 47.7 s, 5.5 GB | 66.8 s, 7.7 GB | 1073 s, 43.0 GB |

![threads](results/r1/fig_threads.png)

#### Vocab

| vocab | toki | compact | parity-toki | parity-compact | HF #1974 | parity MAE plain → parity-aware |
|---|---|---|---|---|---|---|
| 32k | 27.8 s, 3.4 GB | 30.3 s, 5.8 GB | 43.4 s, 4.3 GB | 78.2 s, 7.4 GB | 747 s, 41.8 GB | 0.094 → 0.008 |
| 64k | 27.0 s, 3.9 GB | 33.0 s, 6.1 GB | 47.3 s, 4.8 GB | 83.3 s, 7.5 GB | 923 s, 42.6 GB | 0.090 → 0.008 |
| **128k** | 28.8 s, 4.0 GB | 51.2 s, 6.6 GB | 44.7 s, 5.1 GB | 89.5 s, 7.7 GB | 1192 s, 42.6 GB | 0.088 → 0.011 |
| 256k | 37.9 s, 4.1 GB | 51.1 s, 7.1 GB | 55.6 s, 5.2 GB | 82.1 s, 8.2 GB | 1215 s, 43.3 GB | 0.089 → 0.026 |

#### Size

| size | toki | compact | parity-toki | parity-compact | HF #1974 |
|---|---|---|---|---|---|
| 100 MB | 4.2 s, 0.9 GB | 6.2 s, 1.2 GB | 10.5 s, 1.0 GB | 20.2 s, 1.5 GB | 321 s, 6.1 GB |
| **1 GB** | 28.8 s, 4.0 GB | 51.2 s, 6.6 GB | 44.7 s, 5.1 GB | 89.5 s, 7.7 GB | 1192 s, 42.6 GB |
| 10 GB | 247 s, 31.7 GB | 363 s, 50.3 GB | 454 s, 37.0 GB | 521 s, 65.9 GB | not run (too slow) |

**Noise:** the 10 jobs ran side by side on shared nodes and read the text from network storage. Short runs carry a
few seconds of noise, e.g. compact on 4 vs 8 threads (53 vs 51 s), or 16 vs 8 languages. The large gaps (#1974 vs
the rest) are far outside it.

## How many times slower

![time ratios](results/r1/fig_ratio.png)

Time of one trainer divided by another's in the same setting, one dot per setting (colour = which axis was changed);
grey bar = min to max, black tick = median.

| ratio | min | median | max | settings |
|---|---|---|---|---|
| parity-toki / toki | 1.10× | 1.61× | 2.68× | 15 |
| parity-compact / compact | 1.31× | 1.83× | 3.24× | 15 |
| HF #1974 / parity-toki | 4.29× | 20.00× | 50.31× | 14 (no 10 GB) |
| HF `main` / toki (**estimate, not run**) | 3.82× | 21.84× | 88.86× | HF `main`/#2501 (4 samples) × #2501/toki ([toki](https://github.com/nov3o/toki), 108 settings): min×min, median×median, max×max |

Parity-aware training costs 1.1–3.2× the plain trainer it is built on. HF #1974 is 4–50× slower than parity-toki and
the gap grows with the number of languages.
The hatched bar is not measured: HF `main` vs toki's trainer was never run head to head, so it chains the two
comparisons that were, and the range is wide.

## Trainers

| name | what | code |
|---|---|---|
| toki | plain BPE: [toki](https://github.com/nov3o/toki)'s trainer, built on PR [#2501](https://github.com/huggingface/tokenizers/pull/2501)'s engine | branch [`parity-2501`](https://github.com/nov3o/tokenizers/tree/parity-2501) |
| compact | plain BPE, compact trainer | [huggingface/tokenizers#2541](https://github.com/huggingface/tokenizers/pull/2541); branch [`parity-compact`](https://github.com/nov3o/tokenizers/tree/parity-compact) |
| parity-toki | parity-aware BPE on toki's engine | branch [`parity-2501`](https://github.com/nov3o/tokenizers/tree/parity-2501) |
| parity-compact | parity-aware BPE on the compact trainer's engine | branch [`parity-compact`](https://github.com/nov3o/tokenizers/tree/parity-compact) |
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

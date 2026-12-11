# Arke

A bilingual (Turkish–English) language model built from scratch.

*Arke comes from the Greek* arkhe*, "first principle": the starting point of everything. Fitting for a model built from first principles, from the tokenizer up.*

Part of the Arke family, alongside [Arke Code](https://github.com/makdogan2/arke-code), a local coding assistant. (This project was previously called UMAY.)

## Arke-0

A small GPT — a hand-written transformer, built for learning.

- Byte-level BPE tokenizer, vocab 8192, trained on the mixed corpus (`<|endoftext|>` separates documents)
- 6 layers, 6 heads, 384 embedding dim, 256-token context
- 13.88M parameters
- Data: mixed Turkish + English Wikipedia (~120 MB TR + ~80 MB EN), shuffled at document level
- Training: AdamW, linear warmup + cosine decay, bf16 autocast, gradient clipping

## arke0_web

The same architecture, scaled up and trained on the new web corpus (see Data).

- Byte-level BPE tokenizer, vocab 16384, trained on a 50/50 TR/EN sample
- 12 layers, 12 heads, 768 embedding dim, 256-token context, no dropout
- 97.8M parameters (85.0M without embeddings)
- Training: 122,000 steps × 64 × 256 = 2.0B tokens (1.87 epochs of the 1.07B-token corpus,
  ~20 tokens per parameter), 5 h 47 min on one RTX 5070 Ti at 103k tokens/s, in several sessions

## arke0_clean (current model)

arke0_web's exact recipe, trained again on the same corpus with its whitespace normalized
(`data/v2`, see [Whitespace cleaning](#whitespace-cleaning)). Only the data differs: same
architecture, tokenizer, steps and schedule. 5 h 57 min at 95–100k tokens/s, in two sessions.

## Setup

```
uv venv --python 3.12
uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # or .../whl/cpu without a GPU
uv pip install -r requirements.txt   # the rest, pinned; on Windows also Triton, which torch.compile needs
```

On Windows, if the PowerShell execution policy blocks `.venv\Scripts\activate`, skip activation and
call the venv interpreter directly, as in the commands below.

## Data

`data_prep.py` builds a ~4.4 GB corpus, about 50% Turkish and 50% English by bytes:

| Source | Language | License | Used |
|---|---|---|---|
| [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (20231101) | TR + EN | CC BY-SA 3.0 + GFDL | ~200 MB, from `data_download.py` |
| [FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ) `tur_Latn` | TR | ODC-By 1.0 | ~2.1 GB after filtering |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) `sample-10BT` | EN | ODC-By 1.0 | ~2.1 GB after filtering |

The FineWeb datasets are built from Common Crawl and are also subject to its terms of use.

Steps: download parquet files, clean and filter every document (`textclean.py`: template leftovers,
reference sections, date-list pages, pages under 500 characters, repetitive pages with the
Gopher duplicate-line thresholds, whitespace normalized), drop exact duplicates, train a byte-level BPE tokenizer
(vocab 16384) on a 50/50 TR/EN sample, tokenize, and send 1% of the documents to validation.
Work is saved in small shards, so after a crash the same command continues where it stopped.

## Usage

```
.venv\Scripts\python.exe data_download.py           # Wikipedia -> data/mix.txt (--force to rebuild)
.venv\Scripts\python.exe data_prep.py               # -> data/train.bin, val.bin, meta.json, bpe_16384.json
.venv\Scripts\python.exe train.py --name arke1      # train -> arke1.pt (best val), arke1_last.pt, runs/arke1.json
.venv\Scripts\python.exe train.py --name arke1 --resume   # continue an interrupted run
.venv\Scripts\python.exe sample.py --name arke1     # generate text from the checkpoint
.venv\Scripts\python.exe -m unittest test_clean test_model test_train test_cli test_prep test_measure test_sample   # tests: cleaning rules, model and generate, checkpoint guard, learning rate and the training loop, command lines, data pipeline, measuring scripts, sample.py
.venv\Scripts\python.exe check_np.py               # arke_np.py (forward pass in plain NumPy) against PyTorch
.venv\Scripts\python.exe quantize.py --scheme asym  # fake quantization at 16/8/4/2 bits -> loss table
.venv\Scripts\python.exe quantize.py --scheme asym --bits 16 4 --packed --save arke0_web_q4.pt   # refused if that file is on disk: delete or rename it first
.venv\Scripts\python.exe quantize.py --load arke0_web_q4.pt   # measure the 4-bit file alone
.venv\Scripts\python.exe quantize.py --name arke0_clean_last --bits 16 --data data/v2   # full val loss
.venv\Scripts\python.exe sample_stats.py            # cleaned-away whitespace and repetition, in 500 samples per model
.venv\Scripts\python.exe blind_pairs.py             # blind A/B pairs of two sampling settings -> runs/blind/pairs.txt
.venv\Scripts\python.exe blind_pairs.py --score     # count the choices written into pairs.txt
.venv\Scripts\python.exe blind_pairs.py --score --choices judge.txt --agree pairs.txt   # a second judge and the agreement
.venv\Scripts\python.exe plot_scaling.py            # model size experiment from runs/ -> docs/scaling.png
```

- `quantize.py` options:
  - `--name` picks the checkpoint (default `arke0_web_last`, the model the quantization results are for).
  - `--data` picks the folder with the validation sets (default `data`). It stops if the model's
    tokenizer differs from the one the data was tokenized with.
  - `--embedding` also quantizes the token embedding.
  - `--sample` generates text instead of measuring the loss.
  - `--window N` scores on windows of N tokens instead of the model's block size (N cannot be longer),
    so models trained with different context lengths can be compared on the same windows.

- `data_prep.py --smoke` runs the whole pipeline on ~20 MB per source into `data/prep_smoke/`
  in a few minutes; progress goes to `logs/data_prep_smoke.log` (`logs/data_prep.log` for the full
  run, `logs/data_prep_<out>.log` with `--out`).
- `train.py` options: model size (`--n_layer --n_embd --n_head`), `--data <folder>`, `--max-iters`,
  `--eval-every`, `--save-every`, `--seed`, `--no-compile`, `--deterministic`. `--block_size` (default
  256) and `--batch_size` (default 64) set the window length and windows per step; keep their product
  to keep the token budget. `--seq-warmup N` trains the first N steps on half-length windows, twice
  as many per step, then on full windows. A new run stops if `<name>.pt`, `<name>_last.pt` or the run
  log `runs/<name>.json` is already on disk, so a forgotten `--resume` cannot replace a trained model
  with an untrained one; `--overwrite` starts over on purpose and removes the old run's latest state
  and log before its first step. The finished model is always evaluated, also when `--max-iters` is
  not a multiple of `--eval-every`. `--resume` refuses a run that is finished, and says which
  arguments it takes from the checkpoint instead of the command line. Numbers that cannot work
  (`--eval-every 0`, `--until 25:00`, an `--n_embd` that `--n_head` does not divide, files too short
  for the eval windows) are refused in one line before anything is written.
- `sample.py --seed` picks the random draws (default 1337; the same command gives the same text).
  It stops a sample at `<|endoftext|>` (`generate(..., stop_token=...)`) instead of starting a new,
  unrelated document; the other scripts keep generating to the token limit, as their results were
  measured that way. `--prompts "text" ...` continues your own texts instead of the four built-in
  ones; `--tokens`, `--temperature`, `--top_k`, `--top_p` and `--repetition_penalty` set the length
  and the sampling (defaults 200, 0.8, 50, off, off).
- `sample_stats.py --prompts "text" ...` starts the samples from text instead of `<|endoftext|>`;
  `--temperature` and `--top_k` change the sampling (defaults 0.8 and 50); `--top_p` adds nucleus
  sampling, `--repetition_penalty` makes tokens already in the context less likely, and `--top_k 0`
  turns top-k off. `--kv-cache` generates with the KV cache: 7× faster, the same numbers within their
  ± (see [Generating with a KV cache](#generating-with-a-kv-cache)).
- `blind_pairs.py` continues the beginnings of 50 real validation documents (25 TR, 25 EN) once with
  each of two settings (`--first` and `--second`: temperature, top_k, top_p and optionally
  repetition_penalty; 0 turns any of the last three off; defaults 0.8 / 50 / 0 and 1.0 / 0 / 0.9).
  Which one is A is random per pair and kept in `key.json`.
  A reader writes A, B or = for every pair; `--score` counts the wins per language with a two-sided
  sign test. `--choices` scores another filled copy (say, an LLM judge's) and `--agree` counts how
  often two judges chose the same. A folder that already holds a `pairs.txt` or a `key.json` is
  never written to again: a new comparison gets its own `--out`.
- A checkpoint stores the model config, optimizer state, schedule, data folder and random number
  generator states: `sample.py` rebuilds the exact architecture, and `--resume` continues with the
  same training batches as an uninterrupted run. The losses match only closely, not exactly: GPU
  kernels are not bit-exact, so even two uninterrupted runs differ by ~0.0001 after 100 steps, and the
  gap can grow to ~0.008 around the learning-rate peak before it shrinks again. `--deterministic`
  uses only deterministic GPU kernels (`torch.use_deterministic_algorithms`): at arke0_clean's size,
  two 300-step runs gave bit-identical weights, and so did a run stopped at step 150 and resumed from
  its step-100 checkpoint, at no clear cost in speed (93k tokens/s with and without). `--resume`
  keeps the checkpoint's setting. It is off by default, so earlier commands train as before.

Arke-0 below was trained with the earlier pipeline (`data_download.py` -> `tokenizer_bpe.py` ->
`data/bpe.pt`, vocab 8192), which the current `train.py` no longer reads.

## Results

| Model | Data | Params | Steps | Train time | Val loss | ≈ per char |
|---|---|---|---|---|---|---|
| Arke-0 (char) | raw | ~10.8M | 5000 | ~3 min | 1.31 / char | 1.31 |
| Arke-0 (BPE) | raw | 13.88M | 8000 | — | 3.697 / token | 1.107 |
| Arke-0 (BPE) | cleaned | 13.88M | 8000 | 5 min 45 s | 3.718 / token | 1.100 |
| arke0_web | web + Wikipedia | 97.8M | 122,000 | 5 h 47 min | 3.161 / token | TR 0.820, EN 0.792 |
| arke0_clean | same, whitespace normalized | 97.8M | 122,000 | 5 h 57 min | 3.159 / token | TR 0.820, EN 0.791 |

Train time is the training loop on an RTX 5070 Ti (bf16, batch 64). The Arke-0 rows saw 131M
tokens (2.6 epochs of Wikipedia only), arke0_web and arke0_clean 2.0B tokens. arke0_clean is
scored on the cleaned validation set; arke0_web on it: 3.161 as well (see Whitespace cleaning).

On the cleaned corpus (190.3M characters) the BPE tokenizer produces 56.38M tokens, 3.38
characters/token (raw corpus: 56.9M tokens, 3.34). Val loss per token is not comparable across
tokenizers, so the last column divides it by characters/token. The BPE models beat the
character-level one; cleaning barely moves the loss (the validation splits also differ), but it
removed template junk such as `Ankara (; , ;` from the generated text.

### arke0_web vs Arke-0 on the same text

The per-char numbers in the table above come from different validation sets (Arke-0: Wikipedia,
arke0_web: web text), so they cannot be compared directly. Here both models read the same
characters, each through its own tokenizer, scored over every 256-token window:

| Text | Arke-0 (13.9M) | arke0_web (97.8M) | Change |
|---|---|---|---|
| Wikipedia, unseen by both models (32 articles, 0.2M chars) | 1.110 / char | **0.854 / char** | −23% |
| Web TR (`val_tr.bin`, 19.4M chars) | 1.265 / char | **0.820 / char** | −35% |
| Web EN (`val_en.bin`, 20.8M chars) | 1.233 / char | **0.792 / char** | −36% |

The Wikipedia row is the fair comparison: both models trained on Wikipedia and neither saw these
articles (they are in both validation splits). Part of the gap on web text is domain: Arke-0 never
saw web pages and scores 0.12–0.15 worse there than on Wikipedia. The comparison does not
separate the causes: arke0_web is 7× larger, saw 15× more tokens, and has a different tokenizer
and corpus.

Training curve: validation loss kept falling until the end, also in the second epoch. The gap
between train and val loss grew from ~0.02 to ~0.03, a mild sign of memorization that did not
hurt val loss. The in-training eval samples 50 random batches and moves by ±0.008 between evals,
which is more than the late-training improvement (~0.002 per 1000 steps), so `arke0_web.pt`
(the "best" checkpoint, step 118k) is a noisy pick: on the full validation set the last
checkpoint (step 122k) is slightly better, 3.1606 vs 3.1636. `train.py` now scores the same 3,200 evenly spaced
windows at every eval: on these two checkpoints random windows ranked them right in 67% of pairs,
fixed windows in 100%.

Samples: Turkish and English grammar is good (suffixes such as *değiştirilmiştir*, *anılmaktadır*
are correct) and a paragraph stays on topic, but facts are invented, phrases repeat, and the model
sometimes drifts into runs of spaces and line breaks. These most likely came from the Wikipedia
part of the corpus, which still had 614 double spaces per million characters after cleaning
(web text: 0–5), and prompts ending in a space made them far more common. arke0_clean fixes this
(next section).

### Whitespace cleaning

`textclean.normalize_whitespace` is now the last cleaning step. It removes zero-width characters,
turns tabs, non-breaking spaces and other Unicode spaces into one plain space, strips spaces at the
start and end of lines, and keeps at most one empty line in a row. In a sample of 1M characters,
Wikipedia had 1,303 lines starting with a space (43% of articles, left over from removed list
markers), 676 ending with one and 348 double spaces; the web text had almost none. After the
rule, every pattern is at 0 per million characters. The data was tokenized with the same
tokenizer, so the old model can be scored on the new validation set and only the data changes.

| Model | Trained on | Full val (cleaned) | TR / char | EN / char | Samples with cleaned-away whitespace | Longest whitespace run |
|---|---|---|---|---|---|---|
| arke0_web | original data | 3.1612 | 0.8204 | 0.7918 | 9 / 500 (1.8%) | 45 characters |
| arke0_clean | cleaned data | 3.1593 | 0.8202 | 0.7912 | **0 / 500** | 2 (`\n\n`) |

- **The loss does not move.** −0.0019 is less than the gap between two checkpoints of one run
  (118k vs 122k: 0.0030) and than the run-to-run spread measured on v2_xs (std ≈ 0.004, see
  [Model size](#model-size)). Whitespace is a small part of the text, and the cleaned validation set no
  longer contains the runs the old model was trained to predict.
- **The generated text does change.** `sample_stats.py` generates 500 samples of 256 tokens per
  model, starting from `<|endoftext|>` with no prompt (temperature 0.8, top-k 50, same seeds). A
  sample counts if `normalize_whitespace` would change any of its documents. arke0_web writes such
  whitespace in 9 samples, one of them a 45-character loop of `" \n"`, the removed-list-marker
  pattern from Wikipedia. arke0_clean writes none. If both models did it equally often, all 9 would
  land on one model with probability (1/2)^9 ≈ 0.002.
- **The check itself:** on the first 2M validation tokens, the rule flags 282 of 2,284 original
  documents (12.3%) and 0 of 2,290 cleaned ones.
- **Prompts that end in a space made the old model far worse.** A prompt like `"Türkiye, "` leaves
  a lone space token at the end, which is rare before a letter but common before more whitespace
  in the old data. With the old `sample.py` prompts, half of arke0_web's samples had the pattern:

  | How a sample starts (500 samples, 3 of 4 prompts Turkish) | arke0_web: with pattern | loop (8+) | longest run | arke0_clean: with pattern | loop (8+) | longest run |
  |---|---|---|---|---|---|---|
  | no prompt | 1.8% | 0.2% | 45 | 0.0% | 0.0% | 2 |
  | prompts ending in a space | **48.0%** | 2.6% | 257 | 0.0% | 0.0% | 2 |
  | the same prompts, no space at the end | 9.4% | 0.0% | 4 | 0.2% | 0.0% | 2 |

  `sample.py` no longer ends its prompts with a space. `quantize.py --sample` keeps them, because the
  text comparisons in the Quantization section were made with those prompts.

### Repetition

Grammar was the easy part; samples often repeat themselves. `sample_stats.py` measures it on words:
**seq-rep-4** is the share of a document's word 4-grams that already appeared in it
([Welleck et al. 2019](https://arxiv.org/abs/1908.04319), eq. 10, there on tokens), and a **word loop**
is one word three or more times in a row. Real text repeats a little too, so evenly spaced validation
windows of the same length are scored as a reference. 500 samples of 256 tokens, no prompt,
temperature 0.8, top-k 50 (± is the standard error):

| Text | Params | seq-rep-4 | Samples with a word loop |
|---|---|---|---|
| real validation text | – | 0.8% ±0.1 | 0.4% ±0.3 |
| v2_xs | 7.42M | 18.4% ±1.1 | 18.6% ±1.7 |
| v2_s | 17.03M | 17.6% ±1.0 | 9.8% ±1.3 |
| v2_m | 33.72M | 12.9% ±0.8 | 6.4% ±1.1 |
| arke0_clean | 97.8M | 11.9% ±0.8 | 5.4% ±1.0 |
| arke0_web | 97.8M | 10.2% ±0.7 | 3.2% ±0.8 |

Repetition falls as the model grows, but the seq-rep-4 of even the largest models is more than 10×
that of real text. The difference between arke0_clean and arke0_web is under two standard errors on
both measures, so the cleaning did not measurably change it.

**Most of it comes from the sampling settings.** The same arke0_clean, 500 samples per setting,
same seeds:

| Temperature | top-k | seq-rep-4 | Samples with a word loop |
|---|---|---|---|
| 0.6 | 50 | 44.3% ±1.2 | 8.6% ±1.3 |
| 0.8 | 10 | 23.9% ±1.0 | 6.8% ±1.1 |
| 0.8 | 50 | 11.9% ±0.8 | 5.4% ±1.0 |
| 0.8 | 200 | 6.1% ±0.5 | 4.4% ±0.9 |
| 1.0 | 50 | 1.5% ±0.2 | 3.2% ±0.8 |

Sampling closer to the most likely token (lower temperature, smaller k) multiplies the repetition,
as [Holtzman et al. 2019](https://arxiv.org/abs/1904.09751) describe for decoding that maximizes
likelihood. At temperature 1.0 seq-rep-4 is close to real text (0.8%), but word loops are still 8×
more common, and in the four samples per setting we read, the text holds together worse: more
invented names, dates and lists. These numbers do not measure that, so no setting is called best
yet, and the defaults stay at 0.8 and 50.

**Top-p (nucleus) sampling** keeps, at each step, only the most likely tokens whose probabilities
add up to p, so the set is small where the model is sure and large where it is not
([Holtzman et al. 2019](https://arxiv.org/abs/1904.09751)). Same model, samples and seeds, top-k off:

| Temperature | top-p | seq-rep-4 | Samples with a word loop | Samples with cleaned-away whitespace |
|---|---|---|---|---|
| 1.0 | off (pure sampling) | 0.1% ±0.0 | 0.8% ±0.4 | 8.6% ±1.3 |
| 1.0 | 0.95 | 0.5% ±0.1 | 0.8% ±0.4 | 0.6% ±0.3 |
| 1.0 | 0.9 | 0.8% ±0.2 | 0.6% ±0.3 | 0.4% ±0.3 |
| 1.0 | 0.8 | 3.2% ±0.5 | 1.8% ±0.6 | 0.2% ±0.2 |
| 0.8 | 0.9 | 16.6% ±1.0 | 5.4% ±1.0 | 0.2% ±0.2 |
| *real text* | | *0.8% ±0.1* | *0.4% ±0.3* | |

At temperature 1.0 and p 0.9 both repetition numbers match real text within the error of 500
samples, while top-k 50 at the same
temperature still had about 2× real text's seq-rep-4 (1.5%) and 8× its word loops (3.2%). With 5,000 samples
(generated with the KV cache; 2,000 without it agree) a gap to real text remains at p 0.9: seq-rep-4
1.1% ±0.1 against 0.7%, and a word loop in 1.9% ±0.2 of the samples against 0.4%. Without any cut, the rare tokens of the
tail break the text: words of the other language inside a sentence, half words, and whitespace the
cleaning removes in 8.6% of samples. Read by eye, p 0.9 is fluent but drifts from its topic, like
every setting at temperature 1.0. Nothing here measures meaning, so the defaults do not change.
`generate` computes the top-p cut in float32: a bf16 cumulative sum can stall just below p, and at
p 0.95 it kept 7,933 tokens on average instead of 769.

**Repetition penalty** ([Keskar et al. 2019](https://arxiv.org/abs/1909.05858), CTRL, section 4.1)
leaves the sampling cut alone and lowers, before temperature, the score of every token already in
the context: a positive logit is divided by the penalty, a negative one multiplied by it. Same
model, samples and seeds, temperature 0.8, top-k 50:

| Penalty | seq-rep-4 | Samples with a word loop |
|---|---|---|
| off | 11.9% ±0.8 | 5.4% ±1.0 |
| 1.1 | 1.4% ±0.2 | 2.2% ±0.7 |
| 1.2 | 0.2% ±0.0 | 0.4% ±0.3 |
| 1.3 | 0.1% ±0.0 | 0.0% ±0.0 |
| 1.5 | 0.0% ±0.0 | 0.4% ±0.3 |
| *real text* | *0.8% ±0.1* | *0.4% ±0.3* |

Even 1.1 cuts seq-rep-4 by 8×, and from 1.2 on the samples repeat less than real text does: the
penalty also hits what text is supposed to repeat, such as the subject of an article, names, and
common words and punctuation. Reading the four `sample.py` prompts (120 tokens, seed 1337), 1.2 was
fluent with no loops; at 1.5 the text starts to break, with odd punctuation (";", "—") and broken
sentences, as the most common tokens get harder to pick. As with top-p, nothing here measures
meaning, so the defaults do not change.

### Model size

How much does a bigger model help when the data and the training budget stay the same? Three
smaller models were trained on `data/v2` with arke0_clean's recipe: same tokenizer, 122,000 steps ×
64 × 256 = 2.0B tokens, same learning-rate schedule, no dropout. Only the layers, heads and
embedding size change; arke0_clean is the largest point.

![Final loss against model size, and the training curves of the four models](docs/scaling.png)

| Model | Layers / heads / dim | Params | Without embeddings | Tokens per param | Train time | Full val | TR / char | EN / char | Val gain per doubling of params |
|---|---|---|---|---|---|---|---|---|---|
| v2_xs | 4 / 4 / 256 | 7.42M | 3.16M | 270 | 57 min | 3.9085 | 1.0184 | 0.9740 | – |
| v2_s | 6 / 6 / 384 | 17.03M | 10.64M | 117 | 1 h 47 min | 3.5872 | 0.9330 | 0.8959 | 0.268 |
| v2_m | 8 / 8 / 512 | 33.72M | 25.20M | 59 | 2 h 11 min | 3.3937 | 0.8818 | 0.8488 | 0.196 |
| arke0_clean | 12 / 12 / 768 | 97.8M | 85.02M | 20 | 5 h 57 min | 3.1593 | 0.8202 | 0.7912 | 0.153 |

The table is the full validation set, measured with `quantize.py`. The plot uses the 3,200-window
eval from training, which reads 0.003–0.004 higher.

- **Bigger is still better, by less each time.** Each doubling of the parameters lowers the loss by
  0.268, then 0.196, then 0.153. Counting only the parameters outside the embedding, the same
  trend holds: 0.183, 0.156, 0.134. The largest model wins even with 20 tokens per parameter, while
  the smallest gets 270.
- **Memorization grows with size but stays small.** The gap between val and train loss at the last
  eval is 0.009, 0.013, 0.018 and 0.037.
- **Both languages improve together.** Turkish costs more per character than English in every model:
  4.6% more for v2_xs and 3.7% more for arke0_clean.
- **Run-to-run noise is small next to the size effect.** v2_xs was trained three times, changing
  only the seed (initial weights and batches): 3.9085, 3.9042 and 3.9041 on the full validation
  set, a standard deviation of about 0.0025. A fourth run repeated the first seed with
  `--deterministic` and ended at 3.9133, 0.005 from its twin: the same seed does not give the same
  result unless both runs are deterministic. All four runs together have a standard deviation of
  0.0044. The steps between sizes are at least 0.19.
- **What this does not show:** the noise was measured only at the smallest size, with four runs.
  Four points do not say where the curve flattens. Train times are rough: v2_xs took 57 min during
  the night and 38–41 min in the afternoon.

To repeat one size, then redraw the figure:

```
.venv\Scripts\python.exe train.py --name v2_m --data data/v2 --n_layer 8 --n_embd 512 --n_head 8 --dropout 0 --max-iters 122000 --eval-every 1000 --save-every 1000
.venv\Scripts\python.exe plot_scaling.py
```

### Turkish suffixes after an apostrophe

Before BPE runs, a pre-tokenizer cuts the text into pieces, and no token can cross a cut. The
tokenizer uses GPT-2's byte-level rule, which splits off the English endings `'s 't 're 've 'm 'll 'd`.
Turkish puts a suffix after an apostrophe on every proper noun, so it gets cut in odd places:
`Türkiye'de` becomes `Türkiye | 'd | e`, while `Ankara'nın` becomes `Ankara | ' | nın`. A curly
apostrophe (’) is not handled at all: `Türkçe’nin` becomes `Türkçe | ’ | nin`. In the validation
text 2.8% of Turkish words have such a suffix (a quarter of them with ’), and 0.7% of English words.

`experiments/pretok_compare.py` trains two tokenizers on the same sample (300 MB per language, as
`data_prep.py`) and compares them on the first 2M validation tokens per language. One uses GPT-2's
rule. The other uses the same rule, except that an apostrophe right after a letter or digit stays
with the letters that follow it (`Türkiye | 'de`, `Türkçe | ’nin`, `children | ’s`, `it | 's`). The
GPT-2 one came out identical to the tokenizer `data_prep.py` trained on `data/v2`, so it is a fair
baseline.

| Pre-tokenizer | TR chars/token | EN chars/token | Tokens per TR word with apostrophe | Tokens per EN word with apostrophe |
|---|---|---|---|---|
| GPT-2 | 3.851 | 3.965 | 4.00 | 3.07 |
| apostrophe kept with suffix | 3.898 | 3.974 | 3.10 | 2.50 |

Turkish text needs 1.2% fewer tokens and English 0.2% fewer, and a word with an apostrophe drops from
4.00 to 3.10 tokens. The vocabulary spends 101 entries on apostrophe suffixes instead of 14. A suffix
now always maps to the same token (`'de`, `'nın`), so the model no longer has to learn that
`'d + e` and `' + de` mean the same thing.

**Does it lower the loss?** The cleaned `data/v2` shards were tokenized again with the new tokenizer
(`data/v2_apos`: the same documents and validation split, 0.67% fewer training tokens), and v2_xs was
trained on it with the same recipe (122,000 steps × 64 × 256 tokens). Loss per token is not
comparable between tokenizers, since a token covers a different amount of text, so the comparison is
per character, against the three v2_xs seeds:

| Model | TR / char | EN / char |
|---|---|---|
| v2_xs, GPT-2 rule (3 seeds) | 1.0168 – 1.0184 | 0.9731 – 0.9740 |
| v2_xs_apos, apostrophe rule | 1.0188 | 0.9739 |

No gain: English falls inside the seeds' range and Turkish is 0.0004 above the highest seed. At this
size the cleaner suffix tokens neither help nor hurt measurably, so the tokenizer stays as it is.

### Sequence length warmup

Models here read 256 tokens of context. A test on 27 October with the 98M model found 512 tokens
learning more slowly at first, so the context stayed at 256. Sequence length warmup
([Li et al. 2022](https://arxiv.org/abs/2108.06084)) starts training on short sequences and moves
to the full length later. `train.py --seq-warmup N` does a two-step version: for the first N steps
the windows are half the block size and there are twice as many, so every step still has the same
number of tokens and the learning rate schedule is unchanged. Li et al. raise the length linearly
and report that a two-step switch was unstable at their large learning rates; ours is lower.

v2_xs's recipe with `--block_size 512 --batch_size 32` (the same 2.0B tokens), once without warmup
and once with `--seq-warmup 12000` (the first 10%: 64 × 256, then 32 × 512):

| Model | Full v2 val | TR / char | EN / char |
|---|---|---|---|
| 512, no warmup | 3.8650 | 1.0074 | 0.9629 |
| 512, warmup 12,000 steps | **3.8496** | **1.0035** | **0.9589** |
| *v2_xs, 256 (scored on 256-token windows)* | *3.9085* | *1.0184* | *0.9740* |

![Sequence length warmup: val loss of both runs, and the gap after the switch](docs/seq_warmup.png)

The figure shows the validation loss measured during training (`plot_seq_warmup.py`, from the
`runs/` logs).

Warmup lowers the loss by 0.0154 per token, about 0.004 per character in both languages. That is
3.5× the run-to-run spread of v2_xs (std ≈ 0.0044 over four runs). During the warmup itself the
model looks worse, because it is scored on 512-token windows while positions 256–511 of its position table are still
untrained. One evaluation (1,000 steps) after the switch it is already ahead of the run without
warmup and stays ahead to the end; the gap shrinks from 0.037 to 0.015. Both runs train at the same
speed (20 s per 1,000 steps). Limits: one seed per side, 7.4M parameters, one warmup length. At this
size 512 tokens of context also end clearly ahead of 256, unlike the early 98M test of 27 October,
though the 256 model is scored on shorter windows and so gets less context per prediction.

**At 98M.** The same switch was tried on arke0_clean's recipe: `--block_size 512 --batch_size 32
--seq-warmup 12000`, the same 2.0B tokens, saved as `arke0_512w`.

| Model | Scored on | Full v2 val | TR / char | EN / char |
|---|---|---|---|---|
| arke0_clean (256) | 256-token windows | 3.1593 | 0.8202 | 0.7912 |
| arke0_512w (512, warmup) | 512-token windows | **3.0859** | **0.8018** | **0.7722** |
| arke0_512w (512, warmup) | 256-token windows | 3.1718 | 0.8235 | 0.7943 |

- **With all 512 tokens of context,** the new model is 0.073 per token better. That is about 0.019
  per character in both languages, and about 17 times the run-to-run spread measured at 7.4M.
- **On the same 256-token windows,** it is 0.0125 worse than arke0_clean.
- **The 7.4M models show the same pattern** on 256-token windows: v2_xs 3.9085, 512 without warmup
  3.9474, 512 with warmup 3.9315.

So the gain comes from using the longer context, not from better predictions at short range.

A likely reason: in 512-token windows only half of the predictions have at most 255 tokens of
context, while a 256 model trains on nothing else. Warmup gives these short-context predictions
extra training and narrows the gap.

Limits:
- There is no 98M run with 512 tokens and no warmup. So warmup's own share of the 98M gain is not
  measured.
- The 256-token rows are `quantize.py --window 256`: the same computation on shorter windows.
  Without `--window` it scores on the model's own block size.

Training took 7 h 6 min of GPU time, including about 45 minutes shared with a game (arke0_clean:
5 h 57 min). It was stopped twice, once by a power cut and once by hand. Both times `--resume`
continued from the last checkpoint.

**But it repeats more.** `sample_stats.py`, 500 samples per model with the same seeds:

| Sampling | arke0_clean seq-rep-4 | arke0_512w seq-rep-4 | Real text |
|---|---|---|---|
| T 0.8, top-k 50, 256 tokens | 11.9% | 15.4% | 0.8% |
| T 1.0, top-p 0.9, 256 tokens | 0.8% | 1.7% | 0.8% |
| T 0.8, top-k 50, 512 tokens | 19.0% | 25.4% | 1.0% |

The 512-token samples are where the longer context should help, since arke0_clean can no longer see
the start of the text. Even there it repeats more. A lower loss does not have to mean better text, so
**arke0_clean stays the main model.** Whether arke0_512w writes better text with a repetition penalty
has not been tested.

### Generating with a KV cache

`generate` runs the whole context through the model for every new token. Attention is causal, so
the keys and values of a token never change once they are computed. `generate(..., kv_cache=True)`
keeps them in one table per block and runs only the newest token through the blocks.
`experiments/kv_cache_demo.py` shows the idea on a single attention layer.

arke0_clean, bf16, temperature 0.8, top-k 50, nothing else on the GPU:

| Measurement | Plain | KV cache |
|---|---|---|
| `sample_stats.py`, 500 samples × 256 tokens | 49.6 s | **7.1 s** |
| GPU memory PyTorch reserved (in use) | 12.5 GB (1.2 GB) | **1.6 GB** (1.6 GB) |
| One batch, 100 × 256 tokens | 9.4 s | 0.9 s |
| One batch, 100 × 512 tokens | 28.1 s | 19.6 s |
| One prompt, 200 tokens | 0.5 s | 0.7 s |

- **The same text in fp32.** On real validation text, fed one token at a time, the cached logits
  differ from the full forward by at most 0.00024 and the most likely token never changes
  (16 × 256 positions). 20 of 20 sampled rows come out identical.
- **The same distribution in bf16, but not the same samples.** The two paths round differently: the
  largest logit difference is 0.66 and the most likely token changes at 33 of 4,096 positions. That
  is what bf16 itself costs against fp32 (0.51, 46 positions). Only 5–7 of 20 sampled rows stay
  identical, while the statistics agree: seq-rep-4 is 12.2% ±0.8 with the cache and 11.9% ±0.8
  without. So the cache is off by default, the same seed keeps giving the same text as before, and
  `sample_stats.py --kv-cache` turns it on.
- **Where it does not help.** Positions are learned and absolute. Once a text is longer than the
  block size the window slides, every token gets a new position, and the tables no longer fit: from
  there `generate` computes the whole window again (512 tokens: 1.4× faster instead of 10×). A model
  with a longer block keeps its tables longer: `arke0_512w` (512-token block) writes 25 × 512 tokens
  in 1.8 s instead of 9.8 s. For a single prompt there is nothing to gain.
- **Memory.** Without the cache every step works on slightly larger tensors than the step before.
  A likely reason for the 12.5 GB: PyTorch's allocator cannot reuse the smaller blocks it just freed.
  With the cache every step's tensors have the same size.

`test_model.py` checks that both paths write the same tokens on a small model (prompts of
different lengths, the window sliding, stop token, repetition penalty).

## Quantization

`quantize.py` makes `arke0_web_last.pt` smaller with code written from scratch, without a
quantization library. (All numbers in this section are for arke0_web, measured before
arke0_clean existed.) It splits the weights into groups of 64, gives each group its own scale, and
rounds every weight to an integer. The loss is measured on the full validation sets: every 256-token
window is scored, so random sampling adds no noise.

Only the linear weights of the 12 blocks are quantized. That is 84.9M of the 97.8M parameters
(86.8%). The token embedding, LayerNorms and biases stay bf16.

There are two schemes:
- **sym (absmax):** each group maps to −qmax … +qmax with one fp16 scale.
- **asym (min-max):** each group maps its [min, max] onto 0 … 2^bits − 1. It stores an fp16 scale and
  an fp16 minimum, which costs 0.25 bit/weight more at group size 64.

| Bits | sym bit/weight | sym val | asym bit/weight | asym val | asym TR / char | asym EN / char | asym size |
|---|---|---|---|---|---|---|---|
| 16 (bf16) | 16 | 3.1606 | 16 | 3.1606 | 0.8203 | 0.7916 | 195.6 MB |
| 8 | 8.25 | 3.1607 | 8.50 | 3.1607 | 0.8204 | 0.7916 | 116.0 MB |
| 4 | 4.25 | 3.1956 | 4.50 | **3.1846** | 0.8268 | 0.7973 | **73.5 MB** |
| 2 | 2.25 | 9.49 | 2.50 | 4.58 | 1.2046 | 1.1305 | 52.3 MB |

The val columns are loss per token. Sizes include the scales, the minimums and the bf16 parts.

- **8 bits loses nothing measurable:** the loss rises by 0.0001.
- **4 bits:** the loss rises by 0.024 with asym and 0.035 with sym. Part of asym's advantage comes
  from storing more numbers per group. With groups of 32, sym also costs 4.50 bit/weight, and it
  reaches +0.0276. So of the 0.0110 gap between sym and asym at group 64, about 0.0074 comes from
  the smaller groups and only 0.0036 from the scheme.
- **2 bits sym collapses:** val 9.49, close to random guessing (ln 16384 = 9.70). With `qmax = 1` the
  only levels are −1, 0 and +1, so every weight smaller than half of its group's maximum becomes 0.
  In `experiments/quant_demo.py`, 6 of 8 sample weights become 0. asym uses all four levels and
  does not collapse, but 4.58 is still a large loss: training got below it at step 2,000.
- **The embedding is far more sensitive.** With `--embedding` the embedding is quantized too: at
  4 bits the file is 55.4 MB and the loss rises by 0.052. The 12.6M embedding weights add +0.028 on
  their own, as much as the 84.9M block weights, so each embedding weight is about 8× more
  sensitive. Weight tying is the likely cause, since the same matrix is also the output layer. This
  was not tested separately.
- **At the same size, 4 bits beats 2 bits:**

  | Setup | Size | Val |
  |---|---|---|
  | 4-bit with the embedding quantized | 55.4 MB | 3.2125 |
  | 2-bit with the embedding left bf16 | 52.3 MB | 4.5801 |

- **Generated text:** `--sample` uses the same prompts and seed at every bit width, so only the
  weights differ.
  - 8 bits: three of the four texts match 16 bits word for word, and the fourth differs only in its
    last few tokens.
  - 4 bits: the texts diverge early, within the first sentence or right after it, but Turkish and
    English grammar is as good as at 16 bits.
  - 2 bits: unreadable.

### Real 4-bit packing

Fake quantization rounds the weights and turns them right back into floats, so the model in memory
does not get smaller. `--packed` does it for real with 4-bit asym:
- Two 4-bit values share one byte: element 2i goes in the low 4 bits and element 2i+1 in the high
  4 bits.
- Every group of 64 weights also stores an fp16 scale and an fp16 minimum.

Counted from the bytes of the packed tensors, this takes **4.50 bit/weight and 73.5 MB**, the same as
the formula. The val loss matches fake quantization at 3.1846. Unpacking returns the exact 4-bit
values; storing the scale and minimum in fp16 moves a weight by at most 0.0007 (1.1% of one
quantization step).

`--save` writes the packed model to one file. `--load` rebuilds the model from that file alone,
without the original checkpoint:

| File | Size on disk | Val | TR / char | EN / char |
|---|---|---|---|---|
| `arke0_web_last.pt`: training checkpoint | 1,174 MB | 3.1606 | 0.8203 | 0.7916 |
| `arke0_web_q4.pt`: 4-bit asym | **73.6 MB** | 3.1847 | 0.8269 | 0.7973 |

The checkpoint is 16× larger, but 782 MB of it is the AdamW state that resuming training needs. The
fp32 weights are another 391 MB. Measured against bf16 weights alone (195.6 MB), the 4-bit file is
2.7× smaller.

On disk the file holds:
- the config, tokenizer name and group size
- 48 packed matrices
- 76 bf16 tensors
- 66 KB of pickle and zip overhead (0.09%)

The tied embedding is written once. Loading from the file adds 0.0001 to the loss, because the parts
that are not quantized are stored as bf16.

Every script opens `.pt` files with `torch.load(..., weights_only=True)`. In this mode only
tensors, dicts, lists, numbers and strings can come out of a file, so opening a downloaded file
cannot run code.

## Repository layout

```
data_download.py   Wikipedia download -> data/mix.txt
data_prep.py       resumable data pipeline: download, clean, dedup, tokenizer, train/val .bin
textclean.py       cleaning and filtering rules shared by the data scripts
test_clean.py      tests for textclean.py
test_prep.py       tests for data_prep.py: continuing after a crash, duplicates, the tokenizer stamp (temp folder, no download)
model.py           Config dataclass + transformer (Arke0); generate with an optional KV cache
test_model.py      tests for model.py: forward, the sampling rules, generate, the KV cache (tiny model, CPU)
train.py           training loop: memmap data, torch.compile, checkpoints + resume
test_train.py      tests for train.py: checkpoint guard, learning-rate schedule, and the training loop on a tiny model (CPU)
arke_np.py         the forward pass, KV cache and sampling in plain NumPy (a step toward inference in C)
check_np.py        compares arke_np.py with PyTorch on random numbers; fails if they differ
test_cli.py        tests for the scripts' command lines: --help works, arguments that cannot work are refused
requirements.txt   the packages the code imports, at the versions the results were produced with
.github/           workflows/tests.yml: GitHub Actions runs the tests and check_np.py at every push (Windows, CPU build of PyTorch)
sample.py          text generation
test_sample.py     tests for sample.py: run from start to end on a tiny model, its texts compared with the same sampling done in the test
quantize.py        quantization from scratch: 8/4/2-bit loss table, 4-bit packing, --save / --load
sample_stats.py    counts cleaned-away whitespace and repetition in generated samples, compares checkpoints
blind_pairs.py     blind pairwise comparison of two sampling settings, judged by a person
test_measure.py    tests for quantize.py, sample_stats.py and blind_pairs.py: each run from start to end on tiny models and data (CPU)
plot_scaling.py    plots the model size experiment from the runs/<name>.json logs
docs/scaling.png   the figure plot_scaling.py draws, shown in Model size
plot_seq_warmup.py plots the sequence length warmup experiment into docs/seq_warmup.png
count_junk.py      measures leftover junk (CSS, category lines, references) in the corpus
tokenizer_bpe.py   earlier pipeline: BPE tokenizer + data/bpe.pt (vocab 8192); --overwrite to replace an existing bpe.pt
experiments/       learning-phase scripts: char tokenizer, BPE from scratch, attention, quantization and packing demos,
                   pre-tokenizer comparison (pretok_compare.py), KV cache on one attention layer (kv_cache_demo.py)
```

## Roadmap

- [x] Arke-0 — character-level, from scratch
- [x] BPE tokenizer
  - [x] Merge algorithm from scratch (2.43x compression at 1k merges)
  - [x] Byte-level BPE, vocab 8192, trained on the mixed corpus
- [x] LR schedule (warmup + cosine), bf16 autocast
- [x] Data cleaning: template leftovers, list pages, document separators
- [x] `torch.compile` + fused AdamW: 207k -> 251k tokens/s on a 33.7M model
- [x] Checkpoints with exact resume
- [x] Data pipeline: FineWeb2-HQ TR + FineWeb-Edu EN, dedup, 50/50 TR/EN tokenizer (vocab 16384)
- [x] Scaling: arke0_web, 97.8M parameters trained on the new ~4.4 GB corpus (2.0B tokens)
- [x] Quantization from scratch: 8, 4 and 2-bit weights
  - [x] Real 4-bit packing and a standalone file: 1,174 MB checkpoint -> 73.6 MB, val +0.024
- [x] Whitespace cleaning: arke0_clean, same loss, no more whitespace loops (0/500 samples vs 9/500)
- [x] Model size experiment: 7.4M to 97.8M on the same 2.0B tokens, val 3.909 -> 3.159
- [x] KV cache in `generate`: 500 samples in 7.1 s instead of 49.6 s, 1.6 GB of GPU memory instead of 12.5 GB
- [x] Tests for the cleaning rules, the model, `generate` and the checkpoint guard
- [ ] Arke-1 — a conversational assistant with tool use

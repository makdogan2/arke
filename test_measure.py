"""Tests for the measuring scripts: quantize.py, sample_stats.py and blind_pairs.py, run from start to end.

The scripts run as copies in a temporary folder, next to a tiny model and a tiny data folder built here:
a tokenizer trained on a few made-up documents, the val files and meta.json. Nothing is downloaded and the
real data/, runs/ and checkpoints are not touched. The scripts are started with CUDA hidden, so on every
machine they take the CPU path (fp32) and the numbers can be compared with the same computation done here:
the loss, the rounding of the weights and the sampling are written out a second time in this file.

Every check was tried against scripts broken on purpose (7 Dec: 172 single changes to the three scripts,
170 of them turn a test red; the other two do not change what the scripts print on the CPU).

    .venv\\Scripts\\python.exe -m unittest test_measure
"""
import copy
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from model import Arke0, Config
from textclean import EOT

ROOT = Path(__file__).parent
SCRIPTS = ["quantize.py", "sample_stats.py", "blind_pairs.py"]
IMPORTED = ["model.py", "textclean.py"]
NOTE = "note: no CUDA found, running on the CPU in fp32"
BLOCK = 32                                    # the tiny model's block_size

# short words, so that a prompt of a few tokens always has a word end to stop at
TR_WORDS = ("çay şeker öğle üzüm ığdır göl çöl şiir güneş gölge ışık öykü çiçek ağaç yağmur rüzgâr köprü "
            "değer öğüt çığ şölen gümüş çağrı böğür ürün dağ bağ yağ söğüt küçük büyük ölçü çöp şans görüş ünlü").split()
EN_WORDS = ("tea sugar noon grape lake sand poem sun shade light story flower tree rain wind bridge value "
            "advice snow feast silver call side crop hill vine oil willow small large scale dust luck view "
            "known river stone").split()


def documents(words, n=10, length=30):
    """n documents, each a different order of `length` of the words: no word twice in a document,
    so real text built from them has no repeated 4-gram and no word loop."""
    return [" ".join(random.Random(seed).sample(words, length)) for seed in range(n)]


TR_DOCS, EN_DOCS = documents(TR_WORDS), documents(EN_WORDS)
TOKENS = 24                                   # new tokens per sample in the sample_stats.py runs
PROMPT_TOKENS = 16                            # blind_pairs.py --prompt_tokens: a word of the lists is 8 tokens at most,
                                              # so tokens 9 to 16 always hold a word start to cut at

# Three prompts for a run with --tokens 0: the samples are then the prompts themselves, so every cell is known.
# DIRTY, 70 characters without the separator, 12 of them removed by the cleaning:
#   document 1 (complete): a run of 8 spaces (7 removed) and " \n" before the separator (2 removed);
#     "tea" three times in a row, once in capitals; 6 word 4-grams, "tea tea tea çay" twice; 2 of 29 letters Turkish
#   document 2 (cut): "\n" at the start (1 removed) and two spaces at the end (2 removed); 1 word 4-gram
# CLEAN, 45 characters: a short Turkish document, then a longer English one that ends in one space (fine in a
#   cut document), with "it's" (one word) twice in a row and 5 word 4-grams, "it's it's sugar noon" twice
# ONE_TR, 208 characters: every English word once and one Turkish word, 1 of 171 letters Turkish: still English
DIRTY = "Tea tea TEA çay tea tea tea çay        sugar \n" + EOT + "\nsun shade light story  "
CLEAN = "göl" + EOT + "it's it's sugar noon it's it's sugar noon "
ONE_TR = " ".join(EN_WORDS) + " göl"
# Two more, one sample each. DIGITS, 128 characters: 1 of 15 letters Turkish, so Turkish, though "ö" is under 1% of
#   the characters; 4 words, one 4-gram. FOUR_TWICE: 8 words, 5 word 4-grams, "tea sugar noon lake" twice
DIGITS = "tea sugar noon göl" + " 0123456789" * 10
FOUR_TWICE = "tea sugar noon lake tea sugar noon lake"

# a document far below blind_pairs.py's length limit (4 x prompt_tokens), made of the last words of the first document
SHORT = {"tr": " ".join(TR_DOCS[0].split()[-3:]), "en": " ".join(EN_DOCS[0].split()[-3:])}
# two-sided exact sign test for (fewer wins, more wins), worked out by hand: 2 * P(at most `fewer` of n) capped at 1
SIGN_P = {(0, 0): 1.0, (0, 1): 1.0, (0, 2): 0.5, (1, 1): 1.0, (0, 3): 0.25, (1, 2): 1.0, (0, 4): 0.125, (1, 3): 0.625,
          (2, 2): 1.0, (0, 5): 0.0625, (1, 4): 0.375, (2, 3): 1.0}


def filled(pairs_text, choices):
    """pairs.txt with one choice written after each "choice:"."""
    it = iter(choices)
    return re.sub(r"^choice: $", lambda m: "choice: " + next(it), pairs_text, flags=re.M)


def expected_loss(model, ids, T=BLOCK):
    """The mean loss over every non-overlapping window of T tokens, as quantize.py's docstring defines it."""
    n = (len(ids) - 1) // T
    x = torch.tensor([ids[i * T:i * T + T] for i in range(n)])
    y = torch.tensor([ids[i * T + 1:i * T + T + 1] for i in range(n)])
    with torch.no_grad():
        _, loss = model(x, y)
    return loss.item()


def tells_things_apart(model, ids):
    """True if this draw of weights keeps apart every pair of numbers a test must not confuse. Rounding random
    weights moves the loss by a random amount, and for some draws by almost nothing: then a script that did
    not round at all would print the expected number too. (0.6 and 0.005 are typical for 2 and 8 bits.)"""
    val = lambda m, T=BLOCK: expected_loss(m, ids["val"], T)
    plain = val(model)
    pairs = [(expected_loss(model, ids["val_tr"]), expected_loss(model, ids["val_en"]), 0.1),   # the TR and the EN column
             (val(model, 2), plain, 0.02),                                                      # --window 2
             (val(rounded(model, 2)), plain, 0.05),
             (val(rounded(model, 8)), plain, 0.003),
             (val(rounded(model, 2)), val(rounded(model, 2, "asym")), 0.01),                    # sym is not asym
             (val(rounded(model, 4, "asym", fp16=True)), plain, 0.02),                          # --packed
             (val(rounded(model, 4, "asym", group=32, embedding=True)), plain, 0.02)]
    return all(abs(a - b) > margin for a, b, margin in pairs)


def chosen_names(model, embedding=False):
    """The weights quantize.py rounds: the Linear weights of the blocks, with --embedding the token embedding too."""
    names = [n for n, p in model.named_parameters() if n.startswith("blocks.") and p.dim() == 2]
    return names + ["tok_emb.weight"] if embedding else names


def rounded(model, bits, scheme="sym", group=64, embedding=False, fp16=False, rest_bf16=False):
    """A copy of the model with the chosen weights rounded the way quantize.py's help describes, written out again:
    sym: one scale per group (absmax); asym: a scale and a minimum per group (min-max). fp16: scale and minimum
    stored as fp16 (--packed). rest_bf16: every other parameter stored as bf16 (a --save file)."""
    m = copy.deepcopy(model)
    chosen = chosen_names(m, embedding)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name not in chosen:
                if rest_bf16:
                    p.copy_(p.to(torch.bfloat16).float())
                continue
            g = p.reshape(-1, group).clone()
            if scheme == "sym":
                low = torch.zeros(g.size(0), 1)
                scale = g.abs().amax(dim=1, keepdim=True) / (2 ** (bits - 1) - 1)
            else:
                low = g.amin(dim=1, keepdim=True)
                scale = (g.amax(dim=1, keepdim=True) - low) / (2 ** bits - 1)
            q = torch.round((g - low) / scale)
            if fp16:
                scale, low = scale.half().float(), low.half().float()
            p.copy_((q * scale + low).reshape(p.shape))
    return m


class TestMeasuringScripts(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = folder = Path(cls.tmp.name)
        for name in SCRIPTS + IMPORTED:
            shutil.copy(ROOT / name, folder / name)

        # the tokenizer, built the way data_prep.py builds the real one, only much smaller
        def train(vocab_size):
            t = Tokenizer(models.BPE())
            t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            t.decoder = decoders.ByteLevel()
            trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=[EOT], show_progress=False,
                                          initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
            t.train_from_iterator(TR_DOCS + EN_DOCS, trainer)
            return t

        tok = train(300)
        bytes_only = train(257)               # the separator and the 256 bytes, no merges: for data_loop only
        cls.tok, eot = tok, tok.token_to_id(EOT)

        def ids_of(docs):                     # every document ends with <|endoftext|>, as in the real val files
            return [i for d in docs for i in tok.encode(d).ids + [eot]]

        cls.ids = {"val_tr": ids_of(TR_DOCS), "val_en": ids_of(EN_DOCS)}
        cls.ids["val"] = cls.ids["val_tr"] + cls.ids["val_en"]
        cls.meta = {"tokenizer": "bpe_tiny.json",
                    "val_sources": {lang: {"tokens": len(cls.ids[f"val_{lang}"]), "chars": sum(len(d) for d in docs)}
                                    for lang, docs in (("tr", TR_DOCS), ("en", EN_DOCS))}}
        ha = [tok.token_to_id(t) for t in ("h", "a", "Ġ")]    # "ha " as three tokens of the byte alphabet
        assert ha == [bytes_only.token_to_id(t) for t in ("h", "a", "Ġ")]
        # a data folder whose "real text" is one word over and over. " ha", not "ha ": every window then ends
        # with the "a" of its last word, and a window that is one token short has another last word
        loop = (ha[2:] + ha[:2]) * 400
        two_words = (ha + ha[:2] + [eot]) * 200   # another: the document "ha ha" over and over, never 4 words long
        short = {"val_tr": ids_of([SHORT["tr"]] + TR_DOCS), "val_en": ids_of([SHORT["en"]] + EN_DOCS)}   # a short document first
        cls.eot = eot
        for name, files in (("data", cls.ids), ("data2", cls.ids), ("data_tok", cls.ids), ("data_short", short),
                            ("data_loop", {"val": loop}), ("data_two_words", {"val": two_words})):
            (folder / name).mkdir()
            (bytes_only if name == "data_loop" else tok).save(str(folder / name / "bpe_tiny.json"))
            (folder / name / "meta.json").write_text(json.dumps(cls.meta), encoding="utf-8")
            for split, ids in files.items():
                np.array(ids, dtype=np.uint16).tofile(folder / name / f"{split}.bin")

        # data_tok: the same val files next to ANOTHER tokenizer under the same file name
        other = train(290)
        other.save(str(folder / "data_tok" / "bpe_tiny.json"))

        # the model: every parameter drawn with std 0.5, so that rounding the weights really moves the loss.
        # The first seed whose numbers the tests can tell apart: about one draw in four is (26 of the first 100).
        cfg = Config(vocab_size=tok.get_vocab_size(), block_size=BLOCK, n_embd=32, n_head=2, n_layer=2, dropout=0.0)
        for seed in range(200):
            torch.manual_seed(seed)
            cls.model = Arke0(cfg)
            with torch.no_grad():
                for p in cls.model.parameters():
                    p.normal_(0, 0.5)
            cls.model.eval()
            if tells_things_apart(cls.model, cls.ids):
                break
        else:
            raise AssertionError("no draw of weights in 200 seeds fits the tests: see tells_things_apart")
        cls.seed = seed
        torch.save({"model": cls.model.state_dict(), "config": asdict(cfg), "tokenizer": "bpe_tiny.json",
                    "data": "data"}, folder / "tiny.pt")
        # a second model that can only write <|endoftext|>: with a gain of 0 the last LayerNorm gives its bias at every
        # position, and that bias is the (enlarged) output row of the token, so its score is far above every other
        state = {k: v.clone() for k, v in cls.model.state_dict().items()}
        for k in ("tok_emb.weight", "head.weight"):           # one tied matrix, saved under both names
            state[k][eot] *= 10
        state["ln_f.weight"].zero_()
        state["ln_f.bias"].copy_(state["head.weight"][eot])
        torch.save({"model": state, "config": asdict(cfg), "tokenizer": "bpe_tiny.json", "data": "data"},
                   folder / "tiny_eot.pt")

        # a model with a script: no blocks, so the scores of the next token come from the last token and its
        # position alone. At position 0 nothing is added to the token, and only <|endoftext|> there scores a
        # space (160, itself 8, the rest 0). From position 1 on a huge position embedding hides the token: step
        # p scores the p-th token of "ha ha ha ..." 100, one letter it never uses twice 99.5 and every other
        # token 0. Sampling picks between the two, greedy sampling always writes " ha ha ha ha ha ha ha ha".
        scfg = Config(vocab_size=tok.get_vocab_size(), block_size=BLOCK, n_embd=BLOCK, n_head=1, n_layer=0, dropout=0.0)
        script = Arke0(scfg)
        want = torch.zeros(TOKENS - 1, scfg.vocab_size)
        for p, letter in enumerate("bcdefgijklmnopqrstuvwxy"):
            want[p, ha[p % 3]], want[p, tok.token_to_id(letter)] = 100.0, 99.5
        with torch.no_grad():
            script.pos_emb.weight.copy_(1e6 * torch.eye(BLOCK))
            script.pos_emb.weight[0].zero_()
            seen = script.ln_f(script.pos_emb.weight[1:TOKENS])           # what the output layer gets at steps 1 to 23
            rows = torch.linalg.lstsq(seen, want).solution.T              # one row per token; all zeros for <|endoftext|>
            only_at_0 = torch.zeros(BLOCK)                                # a direction none of the steps 1 to 23 has
            only_at_0[0], only_at_0[-1] = 1.0, -1.0
            rows[eot] = only_at_0
            rows[ha[2]] += 20 * only_at_0
            script.tok_emb.weight.copy_(rows)
        torch.save({"model": script.state_dict(), "config": asdict(scfg), "tokenizer": "bpe_tiny.json",
                    "data": "data"}, folder / "script.pt")

        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")     # no CUDA for the scripts, also on a machine that has it

        def run(args):
            return subprocess.run([sys.executable, *args], cwd=folder, env=env, capture_output=True,
                                  text=True, encoding="utf-8", errors="replace", timeout=600)

        def chain(*calls):                    # calls that need each other's files, one after the other
            return [run(c) for c in calls]

        stats = ["sample_stats.py", "--names", "tiny", "--n", "8", "--batch", "4", "--tokens", str(TOKENS)]
        script = ["sample_stats.py", "--names", "script", "--n", "8", "--batch", "4", "--tokens", str(TOKENS),
                  "--data", "data"]
        blind = ["blind_pairs.py", "--name", "tiny", "--n", "4", "--tokens", "12", "--prompt_tokens", str(PROMPT_TOKENS),
                 "--data", "data"]
        blind_any = ["blind_pairs.py", "--tokens", "12", "--prompt_tokens", str(PROMPT_TOKENS)]
        jobs = {
            "quantize": [["quantize.py", "--name", "tiny", "--bits", "16", "2", "8", "--data", "data"]],
            "q_late16": [["quantize.py", "--name", "tiny", "--bits", "2", "16", "8", "--data", "data"]],
            "q_window": [["quantize.py", "--name", "tiny", "--bits", "16", "--window", "2", "--data", "data2"]],
            "q_asym": [["quantize.py", "--name", "tiny", "--scheme", "asym", "--bits", "16", "4", "--group", "32",
                        "--embedding", "--data", "data"]],
            "q_tok": [["quantize.py", "--name", "tiny", "--bits", "16", "--data", "data_tok"]],
            "packed": [["quantize.py", "--name", "tiny", "--scheme", "asym", "--bits", "16", "4", "--packed",
                        "--save", "q4.pt", "--data", "data"],
                       ["quantize.py", "--load", "q4.pt", "--data", "data"]],
            "stats": [stats + ["--data", "data"]],
            "stats_kv": [stats + ["--data", "data", "--kv-cache"]],
            "stats_loop": [stats + ["--data", "data_loop"]],
            "stats_two_words": [stats + ["--data", "data_two_words"]],
            # 10 // 3 = 3 samples per prompt, in batches of 2 and 1
            "stats_prompts": [["sample_stats.py", "--names", "tiny", "--n", "10", "--batch", "2", "--tokens", "0",
                               "--data", "data", "--prompts", DIRTY, CLEAN, ONE_TR]],
            "stats_one_each": [["sample_stats.py", "--names", "tiny", "--n", "2", "--batch", "1", "--tokens", "0",
                                "--data", "data", "--prompts", DIGITS, FOUR_TWICE]],
            "stats_seeds": [stats + ["--data", "data", "--prompts", "x  y", "--examples", "8"]],
            "stats_seeds_before": [stats + ["--data", "data", "--prompts", "x  y", "--examples", "8", "--seed", "1336"]],
            "script": [script],
            "script_top_k": [script + ["--top_k", "1"]],
            "script_temperature": [script + ["--top_k", "0", "--temperature", "0.001"]],
            "script_top_p": [script + ["--top_k", "0", "--top_p", "0.5"]],
            "script_penalty": [script + ["--top_k", "1", "--repetition_penalty", "1000000"]],
            "blind": [blind + ["--out", "runs/b1"]],
            "blind_again": [blind + ["--out", "runs/b2"]],
            # an odd number of pairs, another seed, a repetition penalty, and a data folder whose first document is short
            "blind_odd": [blind_any + ["--name", "tiny", "--n", "5", "--seed", "7", "--first", "0.8", "50", "0", "1.3",
                                       "--data", "data_short", "--out", "runs/b3"]],
            "blind_eot": [blind_any + ["--name", "tiny_eot", "--n", "2", "--data", "data", "--out", "runs/b4"]],
        }
        with ThreadPoolExecutor(max_workers=8) as pool:       # each call starts a Python and imports torch: side by side
            done = list(pool.map(lambda calls: chain(*calls), jobs.values()))
        cls.results = dict(zip(jobs, done))

        # two judges for --score: one picks A everywhere, the other B for the first pair and = for the rest
        b1, b3 = folder / "runs" / "b1", folder / "runs" / "b3"
        for b in (b1, b3):
            b.mkdir(parents=True, exist_ok=True)      # also when blind_pairs.py failed: its tests say so, the others still run
        pairs = (b1 / "pairs.txt").read_text(encoding="utf-8") if (b1 / "pairs.txt").exists() else ""
        (b1 / "all_a.txt").write_text(pairs.replace("choice: ", "choice: A"), encoding="utf-8")
        (b1 / "other.txt").write_text(pairs.replace("choice: ", "choice: B", 1).replace("choice: \n", "choice: =\n"),
                                      encoding="utf-8")
        # files --score must refuse: an unknown letter, a missing choice line, another pair number
        (b1 / "x_at_2.txt").write_text(filled(pairs, "AXAA"), encoding="utf-8")
        text = filled(pairs, "AAAA")
        (b1 / "cut.txt").write_text(text[:text.rfind("choice: ")], encoding="utf-8")    # the last choice line is missing
        (b1 / "moved.txt").write_text(filled(pairs, "AAAA").replace("=== pair 04", "=== pair 05"), encoding="utf-8")
        # two judges for the five pairs of b3: every combination of side and "=", and a small letter each
        pairs3 = (b3 / "pairs.txt").read_text(encoding="utf-8") if (b3 / "pairs.txt").exists() else ""
        (b3 / "j1.txt").write_text(filled(pairs3, "AB==a"), encoding="utf-8")
        (b3 / "j2.txt").write_text(filled(pairs3, "bB=A="), encoding="utf-8")
        score = ["blind_pairs.py", "--score", "--out"]
        jobs = {
            "score": [score + ["runs/b1", "--choices", "all_a.txt", "--agree", "other.txt"]],
            "score_mixed": [score + ["runs/b3", "--choices", "j1.txt", "--agree", "j2.txt"]],
            "score_open": [score + ["runs/b1"]],                                  # pairs.txt itself: nothing filled in
            "score_unknown": [score + ["runs/b1", "--choices", "x_at_2.txt"]],
            "score_cut": [score + ["runs/b1", "--choices", "cut.txt"]],
            "score_moved": [score + ["runs/b1", "--choices", "all_a.txt", "--agree", "moved.txt"]],
        }
        with ThreadPoolExecutor(max_workers=8) as pool:
            done = list(pool.map(lambda calls: chain(*calls), jobs.values()))
        cls.results.update(zip(jobs, done))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def output(self, job, i=0):
        """The lines one call printed, after checking that it ended well and said it is on the CPU."""
        r = self.results[job][i]
        self.assertEqual(r.returncode, 0, r.stderr[-600:])
        self.assertNotIn("Traceback", r.stderr)
        return r.stdout.splitlines()

    # ---- quantize.py

    def quantize_rows(self, lines):
        """{bits: (bits per weight, val, difference to the 16-bit row, tr per char, en per char)}
        The difference is None where the script printed "(   -   )": no 16-bit row before that one."""
        row = re.compile(r"^\s*(\d+) bit \|\s*([\d.]+) bit/weight \|\s*[\d.]+ MB \| val ([\d.]+) \(([+-][\d.]+|   -   )\) "
                         r"\| tr ([\d.]+)/ch \| en ([\d.]+)/ch")
        found = [row.match(line) for line in lines]
        return {int(m.group(1)): tuple(None if x.strip() == "-" else float(x) for x in m.groups()[1:]) for m in found if m}

    def test_quantize_prints_the_loss_of_every_window_of_the_three_val_files(self):
        lines = self.output("quantize")
        self.assertTrue(lines[0].startswith(NOTE), lines[0])
        rows = self.quantize_rows(lines)
        self.assertEqual(list(rows), [16, 2, 8])
        want = {name: expected_loss(self.model, ids) for name, ids in self.ids.items()}
        per_token = {lang: v["chars"] / v["tokens"] for lang, v in self.meta["val_sources"].items()}
        bpw, val, diff, tr, en = rows[16]
        self.assertEqual((bpw, diff), (16.0, 0.0))
        self.assertAlmostEqual(val, want["val"], delta=1e-3)
        self.assertAlmostEqual(tr, want["val_tr"] / per_token["tr"], delta=1e-3)
        self.assertAlmostEqual(en, want["val_en"] / per_token["en"], delta=1e-3)
        self.assertNotAlmostEqual(want["val_tr"], want["val_en"], delta=0.01)     # or the two columns could be swapped

    def test_quantize_rows_are_the_loss_of_the_model_with_rounded_weights(self):
        rows = self.quantize_rows(self.output("quantize"))
        self.assertEqual((rows[8][0], rows[2][0]), (8.25, 2.25))          # bits + one fp16 scale per 64 weights
        for bits in (8, 2):
            self.assertAlmostEqual(rows[bits][1], expected_loss(rounded(self.model, bits), self.ids["val"]), delta=1e-3)
            self.assertAlmostEqual(rows[bits][2], rows[bits][1] - rows[16][1], delta=1.01e-4)   # the printed difference

    def test_quantize_difference_is_to_the_16_bit_row_and_empty_before_one(self):
        rows = self.quantize_rows(self.output("q_late16"))
        self.assertEqual(list(rows), [2, 16, 8])
        self.assertIsNone(rows[2][2])                                     # first row, but not the model as it is
        self.assertEqual(rows[16][2], 0.0)
        self.assertAlmostEqual(rows[8][2], rows[8][1] - rows[16][1], delta=1.01e-4)
        self.assertNotAlmostEqual(rows[8][2], rows[8][1] - rows[2][1], delta=0.01)     # not to the first row
        self.assertEqual([rows[b][1] for b in (2, 16, 8)],                # the order changes no loss
                         [self.quantize_rows(self.output("quantize"))[b][1] for b in (2, 16, 8)])
        self.assertIsNone(self.quantize_rows(self.output("packed", 1))[4][2])           # --load: one row, no reference

    def test_quantize_saves_a_packed_model_and_says_so(self):
        saving, loading = self.output("packed"), self.output("packed", 1)
        self.assertTrue(any(line.startswith("saved q4.pt:") for line in saving), saving)
        self.assertTrue((self.folder / "q4.pt").exists())
        self.assertTrue(loading[0].startswith(NOTE), loading[0])
        self.assertTrue(loading[1].startswith("q4.pt ("), loading[1])

    def test_quantize_first_line_says_which_share_of_the_weights_is_rounded(self):
        params = dict(self.model.named_parameters())
        share = sum(params[n].numel() for n in chosen_names(self.model)) / sum(p.numel() for p in params.values())
        self.assertIn(f"({share:.1%}) in groups of 64, scheme sym", self.output("quantize")[1])

    def test_quantize_size_column_follows_from_the_bits_per_weight(self):
        params = dict(self.model.named_parameters())
        n_total = sum(p.numel() for p in params.values())
        n_quant = sum(params[n].numel() for n in chosen_names(self.model))
        found = [re.match(r"^\s*(\d+) bit \|\s*([\d.]+) bit/weight \|\s*([\d.]+) MB \|", line) for line in self.output("quantize")]
        sizes = {int(m.group(1)): (float(m.group(2)), m.group(3)) for m in found if m}
        self.assertEqual(list(sizes), [16, 2, 8])
        for bits, (bpw, mb) in sizes.items():
            self.assertEqual(mb, f"{(n_quant * bpw + (n_total - n_quant) * 16) / 8 / 1e6:.1f}", bits)
        self.assertNotEqual(sizes[16][1], sizes[2][1])            # or the column could not tell the rows apart

    def test_quantize_packed_rows_are_the_loss_of_the_unpacked_model_at_4_5_bits(self):
        in_memory = self.quantize_rows(self.output("packed"))[4]
        from_file = self.quantize_rows(self.output("packed", 1))[4]
        self.assertEqual((in_memory[0], from_file[0]), (4.5, 4.5))      # 4 bits + (16 + 16) / 64
        ids = self.ids["val"]
        self.assertAlmostEqual(in_memory[1], expected_loss(rounded(self.model, 4, "asym", fp16=True), ids), delta=1e-3)
        self.assertAlmostEqual(from_file[1], expected_loss(rounded(self.model, 4, "asym", fp16=True, rest_bf16=True), ids),
                               delta=1e-3)

    def test_quantize_saved_file_holds_each_parameter_once_packed_or_as_bf16(self):
        self.output("packed")
        f = torch.load(self.folder / "q4.pt", weights_only=True)
        params = dict(self.model.named_parameters())
        chosen = set(chosen_names(self.model))
        self.assertEqual(set(f["packed"]), chosen)
        self.assertEqual(set(f["rest"]), set(params) - chosen)
        self.assertEqual({t.dtype for t in f["rest"].values()}, {torch.bfloat16})
        for n, p in f["packed"].items():
            self.assertEqual((p["q"].dtype, p["q"].numel()), (torch.uint8, params[n].numel() // 2), n)
            for part in ("scale", "low"):
                self.assertEqual((p[part].dtype, p[part].numel()), (torch.float16, params[n].numel() // 64), (n, part))

    def test_quantize_window_scores_on_shorter_windows_and_weighs_a_partial_batch_by_its_size(self):
        lines = self.output("q_window")
        self.assertIn("scoring on windows of 2 tokens; the model's block_size is 32", lines)
        _, val, _, tr, en = self.quantize_rows(lines)[16]
        n = (len(self.ids["val"]) - 1) // 2
        self.assertTrue(n > 256 and n % 256, n)                   # more than one batch of 256 windows, the last one partial
        want = {name: expected_loss(self.model, ids, 2) for name, ids in self.ids.items()}
        per_token = {lang: v["chars"] / v["tokens"] for lang, v in self.meta["val_sources"].items()}
        self.assertAlmostEqual(val, want["val"], delta=1e-3)
        self.assertAlmostEqual(tr, want["val_tr"] / per_token["tr"], delta=1e-3)
        self.assertAlmostEqual(en, want["val_en"] / per_token["en"], delta=1e-3)
        self.assertNotAlmostEqual(want["val"], expected_loss(self.model, self.ids["val"]), delta=0.01)   # 2 is not 32

    def test_quantize_trained_on_note_appears_only_for_another_data_folder(self):
        note = "note: this model was trained on"
        self.assertFalse([line for line in self.output("quantize") if line.startswith(note)])
        self.assertIn(note + " data, and --data (the val sets) is data2", self.output("q_window"))

    def test_quantize_stops_when_the_data_folder_has_another_tokenizer(self):
        r = self.results["q_tok"][0]
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("data_tok was tokenized with bpe_tiny.json", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertEqual(self.quantize_rows(r.stdout.splitlines()), {})

    def test_quantize_asym_without_packing_with_group_and_embedding(self):
        lines = self.output("q_asym")
        params = dict(self.model.named_parameters())
        share = sum(params[n].numel() for n in chosen_names(self.model, True)) / sum(p.numel() for p in params.values())
        self.assertIn(f"({share:.1%}) in groups of 32, scheme asym", lines[1])
        bpw, val, _, _, _ = self.quantize_rows(lines)[4]
        self.assertEqual(bpw, 5.0)                                 # 4 bits + (16 + 16) / 32
        want = expected_loss(rounded(self.model, 4, "asym", group=32, embedding=True), self.ids["val"])
        self.assertAlmostEqual(val, want, delta=1e-3)

    # ---- sample_stats.py

    def stats_rows(self, lines):
        """{(name, lang): (n, with pattern, removed, loop, longest, seq-rep-4, word loop)} from the table."""
        rows = {}
        for line in lines:
            cells = [c.strip() for c in line.split("|")]
            head = cells[0].split()
            if len(cells) == 7 and len(head) >= 3 and head[-2] in ("all", "tr", "en"):
                rows[" ".join(head[:-2]), head[-2]] = (int(head[-1]), *cells[1:])
        return rows

    def test_sample_stats_counts_the_samples_and_finds_no_repetition_in_clean_real_text(self):
        lines = self.output("stats")
        self.assertTrue(lines[0].startswith(NOTE), lines[0])
        self.assertTrue(lines[1].startswith("8 samples x 24 tokens per model, from <|endoftext|>, temperature 0.8, "
                                            "top_k 50,"), lines[1])
        self.assertFalse(lines[1].endswith("KV cache"))
        rows = self.stats_rows(lines)
        self.assertEqual(list(rows), [(name, lang) for name in ("real val text", "tiny") for lang in ("all", "tr", "en")])
        for name in ("real val text", "tiny"):
            self.assertEqual(rows[name, "all"][0], 8)
            self.assertEqual(rows[name, "tr"][0] + rows[name, "en"][0], 8)
        # the val file is the Turkish documents, then the English ones: the evenly spaced windows see both
        self.assertGreaterEqual(rows["real val text", "tr"][0], 2)
        self.assertGreaterEqual(rows["real val text", "en"][0], 2)
        self.assertEqual(rows["real val text", "all"][5:], ("0.0% ±0.0", "0.0% ±0.0"))   # no word twice in a document

    def test_sample_stats_finds_the_loop_in_real_text_that_is_one_word_repeated(self):
        rows = self.stats_rows(self.output("stats_loop"))
        self.assertEqual((rows["real val text", "tr"][0], rows["real val text", "en"][0]), (0, 8))   # "ha": no Turkish letter
        n, _, _, _, _, seq_rep, word_loop = rows["real val text", "all"]
        self.assertEqual(word_loop, "100.0% ±0.0")
        # each of the 8 windows is " ha" 8 times: 5 word 4-grams, 4 of them seen before; no window is Turkish
        self.assertEqual(seq_rep, "80.0% ±0.0")
        self.assertEqual(rows["real val text", "tr"][5:], ("-", "0.0% ±0.0"))

    def test_sample_stats_counts_repetition_inside_a_document_only(self):
        rows = self.stats_rows(self.output("stats_two_words"))
        # "ha ha", separator, "ha ha", ...: no document has four words, and none has a word three times
        self.assertEqual(rows["real val text", "all"][5:], ("-", "0.0% ±0.0"))

    def test_sample_stats_measures_exactly_what_three_known_samples_contain(self):
        rows = self.stats_rows(self.output("stats_prompts"))
        #        n  with pattern    removed/1k  loop (8+)       longest  seq-rep-4      word loop
        want = {"tr":  (3, "100.0% ±0.0", "171.43", "100.0% ±0.0", "8", "14.3% ±0.0", "100.0% ±0.0"),   # DIRTY: 12 of 70; 1/7
                "en":  (6, "0.0% ±0.0",   "0.00",   "0.0% ±0.0",   "1", "10.0% ±4.5", "0.0% ±0.0"),     # CLEAN 1/5, ONE_TR 0
                "all": (9, "33.3% ±15.7", "37.15",  "33.3% ±15.7", "8", "11.4% ±3.0", "33.3% ±15.7")}   # 36 of 3 x 323
        for lang, cells in want.items():
            self.assertEqual(rows["tiny", lang], cells, lang)

    def test_sample_stats_one_sample_has_no_spread_and_turkish_is_a_share_of_the_letters(self):
        rows = self.stats_rows(self.output("stats_one_each"))
        #        n  with pattern  removed/1k  loop (8+)    longest  seq-rep-4      word loop
        want = {"tr":  (1, "0.0% ±0.0", "0.00", "0.0% ±0.0", "1", "-",           "0.0% ±0.0"),   # DIGITS: 0 of 1
                "en":  (1, "0.0% ±0.0", "0.00", "0.0% ±0.0", "1", "-",           "0.0% ±0.0"),   # FOUR_TWICE: 1 of 5
                "all": (2, "0.0% ±0.0", "0.00", "0.0% ±0.0", "1", "10.0% ±10.0", "0.0% ±0.0")}   # mean of 0% and 20%
        for lang, cells in want.items():
            self.assertEqual(rows["tiny", lang], cells, lang)

    def test_sample_stats_gives_every_batch_its_own_seed_and_the_same_seeds_to_every_run(self):
        examples = [line for line in self.output("stats_seeds") if line.startswith("[")]
        self.assertEqual(len(examples), 8)            # every sample has the prompt's two spaces, so every one is shown
        self.assertEqual(len(set(examples)), 8)       # the second batch is not the first one again
        # seeds 1337 and 1338 here, 1336 and 1337 in the other run: they share the four samples of seed 1337
        before = [line for line in self.output("stats_seeds_before") if line.startswith("[")]
        self.assertEqual(len(set(examples) & set(before)), 4)
        model = lambda lines: [line for line in lines if line.startswith(("tiny", "["))]
        # other real text and another tokenizer in --data: the same samples, decoded with the model's tokenizer
        self.assertEqual(model(self.output("stats_loop")), model(self.output("stats")))

    def test_sample_stats_passes_the_sampling_arguments_on_to_generate(self):
        ha_only = ("80.0% ±0.0", "100.0% ±0.0")       # " ha" 8 times in every sample
        self.assertNotEqual(self.stats_rows(self.output("script"))["script", "all"][5:], ha_only)   # the defaults do sample
        for job in ("script_top_k", "script_temperature", "script_top_p"):
            self.assertEqual(self.stats_rows(self.output(job))["script", "all"][5:], ha_only, job)
        # with the penalty " ", "h" and "a" cannot come twice: " ha" and then 21 letters, one word in all
        self.assertEqual(self.stats_rows(self.output("script_penalty"))["script", "all"][5:], ("-", "0.0% ±0.0"))

    def test_sample_stats_starts_from_the_separator_and_leaves_it_out_of_the_sample(self):
        # the script model writes a space after <|endoftext|> and after no other token, so a sample that begins
        # with one was started from the separator. The cleaning would remove that space: 1 of 24 characters
        lines = self.output("script_top_k")
        self.assertEqual(self.stats_rows(lines)["script", "all"][:5], (8, "100.0% ±0.0", "41.67", "0.0% ±0.0", "1"))
        self.assertEqual([line for line in lines if line.startswith("[")],
                         ["[en, run 1, removed 1] ' ha ha ha ha ha ha ha ha'"] * 3)   # the text begins after the separator

    def test_sample_stats_with_the_kv_cache_says_so_and_scores_the_same_real_text(self):
        plain, cached = self.output("stats"), self.output("stats_kv")
        self.assertTrue(cached[1].endswith(", KV cache"), cached[1])
        real = lambda lines: [line for line in lines if line.startswith("real val text")]
        self.assertEqual(real(cached), real(plain))
        self.assertEqual(self.stats_rows(cached)["tiny", "all"][0], 8)

    # ---- blind_pairs.py

    def blind_files(self, out):
        folder = self.folder / "runs" / out
        return (folder / "pairs.txt").read_text(encoding="utf-8"), json.loads((folder / "key.json").read_text(encoding="utf-8"))

    def test_blind_pairs_writes_prompts_from_the_val_documents_and_a_key_for_them(self):
        lines = self.output("blind")
        self.assertTrue(lines[0].startswith(NOTE), lines[0])
        self.assertIn("(4 pairs: T 0.8, top-k 50 vs T 1, top-p 0.9)", lines[-1])
        text, key = self.blind_files("b1")
        self.assertEqual((key["name"], key["first"], key["second"]), ("tiny", [0.8, 50.0, 0.0, 0.0], [1.0, 0.0, 0.9, 0.0]))
        self.assertEqual(sorted(p["lang"] for p in key["pairs"]), ["en", "en", "tr", "tr"])
        for p in key["pairs"]:
            self.assertEqual({p["A"], p["B"]}, {"first", "second"})
        self.assertEqual(re.findall(r"^=== pair (\d+)", text, re.M), ["01", "02", "03", "04"])
        self.assertEqual(len(re.findall(r"^choice: $", text, re.M)), 4)
        self.assertEqual(len(re.findall(r"^A: …", text, re.M)), 4)
        self.assertEqual(len(re.findall(r"^B: …", text, re.M)), 4)
        prompts = re.findall(r"^prompt: (.*)$", text, re.M)
        for prompt, p in zip(prompts, key["pairs"]):
            docs = TR_DOCS if p["lang"] == "tr" else EN_DOCS
            self.assertGreaterEqual(len(prompt), 3)                                  # a whole word at least
            self.assertTrue(any(d.startswith(prompt) for d in docs), prompt)      # the beginning of a real document
            self.assertTrue(any(d.startswith(prompt + " ") for d in docs), prompt)   # cut at the end of a word

    def test_blind_pairs_writes_the_same_files_again_from_the_same_seed(self):
        self.output("blind_again")
        self.assertEqual(self.blind_files("b2"), self.blind_files("b1"))

    def test_score_counts_each_choice_for_the_setting_the_key_names(self):
        lines = self.output("score")
        _, key = self.blind_files("b1")
        self.assertEqual(lines[0], "tiny: first = T 0.8, top-k 50, second = T 1, top-p 0.9 (all_a.txt)")
        counts = {}
        for line in lines[1:4]:
            m = re.match(r"^(\w+)\s+first\s+(\d+) \| second\s+(\d+) \| tie\s+(\d+) \| sign test p = ([\d.]+)$", line)
            self.assertIsNotNone(m, line)
            counts[m.group(1)] = tuple(int(x) for x in m.groups()[1:4])
            first, second = counts[m.group(1)][:2]
            self.assertAlmostEqual(float(m.group(5)), SIGN_P[min(first, second), max(first, second)], delta=0.00051, msg=line)
        for lang in ("all", "tr", "en"):                      # judge all_a.txt chose A in every pair
            a_side = [p["A"] for p in key["pairs"] if lang in ("all", p["lang"])]
            self.assertEqual(counts[lang], (a_side.count("first"), a_side.count("second"), 0))
        self.assertEqual(sorted(counts["all"][:2]), [1, 3])   # an uneven split, or the sign test is 1.000 whatever it does
        # the other judge: B for pair 1, = for the rest. No pair with the same choice, one where both picked a side
        self.assertEqual(lines[4], "agreement with other.txt: same choice in 0/4 pairs; "
                                   "where both picked a side, the same side in 0/1")

    def pair_texts(self, text):
        """[(prompt, A text, B text)] of pairs.txt"""
        return re.findall(r"^prompt: ([^\n]*)\n\nA: …(.*?)\n\nB: …(.*?)\n\nchoice: $", text, re.M | re.S)

    def continuation(self, prompt, setting, seed, tokens=12):
        """What blind_pairs.py must write after this prompt: sampled here, on the same machine with the same torch."""
        t, k, p, r = setting
        ids = self.tok.encode(prompt).ids
        torch.manual_seed(seed)
        out = self.model.generate(torch.tensor([ids]), tokens, temperature=t, top_k=int(k) or None, top_p=p or None,
                                  repetition_penalty=r or None, stop_token=self.eot)
        new = out[0, len(ids):].tolist()
        ended = self.eot in new
        return self.tok.decode(new[:new.index(self.eot)] if ended else new) + (" [end of text]" if ended else " [...]")

    def test_blind_pairs_texts_are_the_settings_of_the_key_sampled_from_seed_plus_pair_number(self):
        lines = lambda s: re.sub(r"[\r\n]+", "\n", s)      # a sampled \r comes back from the file as \n
        for job, out, seed in (("blind", "b1", 1337), ("blind_odd", "b3", 7)):
            self.output(job)
            text, key = self.blind_files(out)
            found = self.pair_texts(text)
            self.assertEqual(len(found), len(key["pairs"]))
            for i, ((prompt, a, b), p) in enumerate(zip(found, key["pairs"]), 1):
                for got, name in ((a, p["A"]), (b, p["B"])):
                    self.assertEqual(lines(got), lines(self.continuation(prompt, key[name], seed + i)), (out, i, name))
        # b3's first setting has a repetition penalty: without it at least one of its texts must come out differently
        text, key = self.blind_files("b3")
        no_penalty = key["first"][:3] + [0.0]
        self.assertTrue(any(self.continuation(prompt, key["first"], 7 + i) != self.continuation(prompt, no_penalty, 7 + i)
                            for i, (prompt, _, _) in enumerate(self.pair_texts(text), 1)))

    def test_blind_pairs_draws_which_setting_is_a(self):
        for out, seed in (("b1", 1337), ("b3", 7)):
            _, key = self.blind_files(out)
            self.assertEqual({p["A"] for p in key["pairs"]}, {"first", "second"}, out)
            # one draw per pair from a generator of its own, seeded seed + 1 (seed itself mixed the languages):
            # the files of an old comparison come out again only while this stays
            order = random.Random(seed + 1)
            self.assertEqual([p["A"] for p in key["pairs"]],
                             ["first" if order.random() < 0.5 else "second" for _ in key["pairs"]], out)

    def test_blind_pairs_takes_the_first_and_the_last_document_and_as_many_whole_words_as_fit(self):
        text, key = self.blind_files("b1")
        prompts = re.findall(r"^prompt: (.*)$", text, re.M)
        for lang, docs in (("tr", TR_DOCS), ("en", EN_DOCS)):
            mine = [prompt for prompt, p in zip(prompts, key["pairs"]) if p["lang"] == lang]
            self.assertEqual(sorted(docs.index(d) for prompt in mine for d in docs if d.startswith(prompt + " ")), [0, 9])
            for prompt in mine:
                doc = next(d for d in docs if d.startswith(prompt + " "))
                one_more = " ".join(doc.split()[:len(prompt.split()) + 1])
                self.assertLessEqual(len(self.tok.encode(prompt).ids), PROMPT_TOKENS, prompt)
                self.assertGreater(len(self.tok.encode(one_more).ids), PROMPT_TOKENS, prompt)     # the next word would not fit

    def test_blind_pairs_odd_n_gives_the_extra_pair_to_english_mixes_the_languages_and_skips_short_documents(self):
        lines = self.output("blind_odd")
        self.assertIn("(5 pairs: T 0.8, top-k 50, penalty 1.3 vs T 1, top-p 0.9)", lines[-1])
        text, key = self.blind_files("b3")
        langs = [p["lang"] for p in key["pairs"]]
        self.assertEqual(sorted(langs), ["en", "en", "en", "tr", "tr"])
        self.assertNotEqual(langs, ["tr", "tr", "en", "en", "en"])               # shuffled: not all Turkish first
        prompts = re.findall(r"^prompt: (.*)$", text, re.M)
        self.assertEqual(len(prompts), 5)
        for prompt, p in zip(prompts, key["pairs"]):
            docs = TR_DOCS if p["lang"] == "tr" else EN_DOCS                      # the long documents only
            self.assertTrue(any(d.startswith(prompt + " ") for d in docs), prompt)
        for lang, docs, want in (("tr", TR_DOCS, [0, 9]), ("en", EN_DOCS, [0, 4, 9])):
            mine = [prompt for prompt, p in zip(prompts, key["pairs"]) if p["lang"] == lang]
            self.assertEqual(sorted(docs.index(d) for prompt in mine for d in docs if d.startswith(prompt + " ")), want)

    def test_blind_pairs_marks_a_text_the_model_ended_itself(self):
        self.output("blind_eot")
        text, _ = self.blind_files("b4")
        self.assertEqual([(a, b) for _, a, b in self.pair_texts(text)], [(" [end of text]", " [end of text]")] * 2)

    def test_score_counts_b_and_ties_and_small_letters_and_compares_two_judges(self):
        lines = self.output("score_mixed")
        _, key = self.blind_files("b3")
        for line, lang in zip(lines[1:4], ("all", "tr", "en")):
            m = re.match(r"^(\w+)\s+first\s+(\d+) \| second\s+(\d+) \| tie\s+(\d+) \| sign test p = ([\d.]+)$", line)
            self.assertIsNotNone(m, line)
            won = ["tie" if c == "=" else p[c] for p, c in zip(key["pairs"], "AB==A") if lang in ("all", p["lang"])]
            first, second = won.count("first"), won.count("second")
            self.assertEqual((m.group(1), *(int(x) for x in m.groups()[1:4])), (lang, first, second, won.count("tie")))
            self.assertAlmostEqual(float(m.group(5)), SIGN_P[min(first, second), max(first, second)], delta=0.00051, msg=line)
        # j1 AB==a, j2 bB=A=: the same choice in pairs 2 and 3; both picked a side in pairs 1 and 2, the same one in pair 2
        self.assertEqual(lines[4], "agreement with j2.txt: same choice in 2/5 pairs; "
                                   "where both picked a side, the same side in 1/2")

    def test_score_stops_with_one_sentence_on_open_unknown_or_missing_choices(self):
        # the last column: what must not be printed. No table for choices that cannot be counted, no agreement
        # line for a second judge whose file lists other pairs
        for job, message, never in (
                ("score_open", "every choice in pairs.txt must be A, B or =; still open: 1, 2, 3, 4", "sign test"),
                ("score_unknown", "every choice in x_at_2.txt must be A, B or =; still open: 2", "sign test"),
                ("score_cut", "4 pairs and 3 choice lines in cut.txt, the key has 4", "sign test"),
                ("score_moved", "all_a.txt and moved.txt list different pairs", "agreement with")):
            r = self.results[job][0]
            self.assertNotEqual(r.returncode, 0, job)
            self.assertNotIn("Traceback", r.stderr, job)
            self.assertEqual(r.stderr.strip().splitlines()[-1], message)
            self.assertNotIn(never, r.stdout, job)


if __name__ == "__main__":
    unittest.main()

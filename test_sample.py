"""Tests for sample.py, run from start to end.

sample.py runs as a copy in a temporary folder, next to tiny checkpoints and a tiny tokenizer built here.
The texts it prints are compared with the same sampling done in this file: the same seed, the same call of
model.generate, on the same device. CUDA is hidden from sample.py, so it picks MPS on a Mac that has it
and the CPU everywhere else; the sampling here runs on that device too.

    .venv\\Scripts\\python.exe -m unittest test_sample
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from model import Arke0, Config
from test_measure import EN_DOCS, TR_DOCS      # the made-up documents of the measuring tests
from textclean import EOT

ROOT = Path(__file__).parent
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"     # what sample.py picks when it finds no CUDA
RULE = "=" * 60                                                     # the line sample.py prints before every text
PROMPTS = ["tea sugar", "çay şeker öğle", "The lake"]              # Turkish letters too: the output must keep them
TOKENS = 12


class TestSample(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = folder = Path(cls.tmp.name)
        for name in ("sample.py", "model.py"):
            shutil.copy(ROOT / name, folder / name)

        cls.tok = tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.train_from_iterator(TR_DOCS + EN_DOCS, trainers.BpeTrainer(
            vocab_size=300, special_tokens=[EOT], show_progress=False, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        cls.eot = eot = tok.token_to_id(EOT)
        (folder / "data").mkdir()
        tok.save(str(folder / "data" / "bpe_tiny.json"))
        tok.save(str(folder / "data" / "bpe_8192.json"))     # the name sample.py falls back to for the oldest checkpoints

        # The model: every parameter drawn with std 0.5. An untrained model (std 0.02) gives every token almost
        # the same score; with these weights the scores are far apart, so temperature, top-k, top-p and the
        # penalty each change which tokens are drawn.
        cls.cfg = cfg = Config(vocab_size=tok.get_vocab_size(), block_size=16, n_embd=32, n_head=2, n_layer=2, dropout=0.0)
        torch.manual_seed(0)
        cls.model = Arke0(cfg)
        with torch.no_grad():
            for p in cls.model.parameters():
                p.normal_(0, 0.5)
        cls.model.eval().to(DEVICE)
        state = {k: v.cpu() for k, v in cls.model.state_dict().items()}

        def save(name, **extra):
            torch.save({"model": state, "config": asdict(cfg), **extra}, folder / f"{name}.pt")

        # as train.py writes a <name>_last.pt between two evals: saved at step 45, the last eval at step 40,
        # and that one is not the best of the run (step 30)
        save("tiny", tokenizer="bpe_tiny.json", step=45, best_val=2.0,
             history=[{"step": 30, "val": 2.0}, {"step": 40, "val": 2.25}])
        save("no_history", tokenizer="bpe_tiny.json", step=17, best_val=3.5)      # an older checkpoint
        save("oldest", step=9, val_loss=4.125)                                    # the oldest: no tokenizer name either
        save("no_val", tokenizer="bpe_tiny.json", step=5)
        # A model that can only write <|endoftext|>: with a gain of 0 the last LayerNorm gives its bias at every
        # position, and that bias is the (enlarged) output row of the token, so its score is far above the rest.
        only_eot = {k: v.clone() for k, v in state.items()}
        for k in ("tok_emb.weight", "head.weight"):           # one tied matrix, saved under both names
            only_eot[k][eot] *= 10
        only_eot["ln_f.weight"].zero_()
        only_eot["ln_f.bias"].copy_(only_eot["head.weight"][eot])
        torch.save({"model": only_eot, "config": asdict(cfg), "tokenizer": "bpe_tiny.json", "step": 1}, folder / "eot.pt")

        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")     # no CUDA for sample.py, also on a machine that has it

        def run(args):
            # The output is read as bytes: this model also writes control characters, and reading as text would
            # turn a "\r" it wrote into "\n". Only the line ends that print itself wrote on Windows are undone.
            r = subprocess.run([sys.executable, "sample.py", *args], cwd=folder, env=env, capture_output=True, timeout=300)
            r.stdout, r.stderr = (b.decode("utf-8", errors="replace").replace(os.linesep, "\n") for b in (r.stdout, r.stderr))
            return r

        base = ["--name", "tiny", "--tokens", str(TOKENS), "--prompts", *PROMPTS]
        cls.calls = {
            "plain": base,
            "again": base,
            "seed": base + ["--seed", "7"],
            "top_k": base + ["--top_k", "3"],
            "no_top_k": base + ["--top_k", "0"],
            "temperature": base + ["--temperature", "0.3"],
            "top_p": base + ["--top_k", "0", "--top_p", "0.5"],
            "penalty": base + ["--repetition_penalty", "3"],
            "long": ["--name", "tiny", "--tokens", "40", "--prompts", PROMPTS[0]],     # past block_size 16: the window slides
            "defaults": ["--name", "tiny"],
            "eot": ["--name", "eot", "--tokens", str(TOKENS), "--prompts", PROMPTS[0]],
            "no_history": ["--name", "no_history", "--tokens", "2", "--prompts", PROMPTS[0]],
            "oldest": ["--name", "oldest", "--tokens", "2", "--prompts", PROMPTS[0]],
            "no_val": ["--name", "no_val", "--tokens", "2", "--prompts", PROMPTS[0]],
            "top_k_vocab": base + ["--top_k", "300"],             # the whole vocabulary: allowed, the same as off
            "top_k_above_vocab": base + ["--top_k", "301"],
            "empty_prompt": ["--name", "tiny", "--prompts", ""],
        }
        with ThreadPoolExecutor(max_workers=8) as pool:       # each call starts a Python and imports torch: side by side
            cls.results = dict(zip(cls.calls, pool.map(run, cls.calls.values())))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    # --- helpers ---

    def lines(self, call):
        r = self.results[call]
        self.assertEqual(r.returncode, 0, r.stderr[-600:])
        self.assertNotIn("Traceback", r.stderr)
        return r.stdout.split("\n")

    def texts(self, call):
        """The texts one call printed, one per prompt: what stands between the lines of 60 "="."""
        texts = "\n".join(self.lines(call)).split(RULE + "\n")[1:]
        for t in texts:
            self.assertTrue(t.endswith("\n"), repr(t[-20:]))
        return [t[:-1] for t in texts]                        # without the line end that print added

    def ids_here(self, prompt, tokens=TOKENS, seed=1337, temperature=0.8, top_k=50, top_p=None,
                 repetition_penalty=None, model=None):
        """The token ids sample.py must end up with for one prompt: its defaults, written out again."""
        torch.manual_seed(seed)                               # every prompt starts from the seed again
        idx = torch.tensor([self.tok.encode(prompt).ids], device=DEVICE)
        return (model or self.model).generate(idx, tokens, temperature, top_k, stop_token=self.eot, top_p=top_p,
                                              repetition_penalty=repetition_penalty)[0].tolist()

    def sampled_here(self, prompt, **setting):
        """What sample.py must print for one prompt."""
        return self.tok.decode(self.ids_here(prompt, **setting), skip_special_tokens=False).replace(EOT, "\n" + EOT)

    # --- the tests ---

    def test_every_prompt_is_continued_with_the_tokens_sampled_here_from_the_same_seed(self):
        texts = self.texts("plain")
        self.assertEqual(texts, [self.sampled_here(p) for p in PROMPTS])
        for prompt, text in zip(PROMPTS, texts):
            self.assertTrue(text.startswith(prompt), text)   # the prompt itself comes first, Turkish letters intact
            self.assertGreater(len(text), len(prompt))
        self.assertEqual(self.texts("again"), texts)          # the same command gives the same text

    def test_seed_and_the_sampling_arguments_reach_generate(self):
        plain = self.texts("plain")
        self.assertEqual(self.texts("top_k_vocab"), self.texts("no_top_k"))
        settings = {"seed": dict(seed=7), "top_k": dict(top_k=3), "no_top_k": dict(top_k=None),
                    "temperature": dict(temperature=0.3), "top_p": dict(top_k=None, top_p=0.5),
                    "penalty": dict(repetition_penalty=3.0)}
        for call, setting in settings.items():
            with self.subTest(call=call):
                texts = self.texts(call)
                self.assertEqual(texts, [self.sampled_here(p, **setting) for p in PROMPTS])
                self.assertNotEqual(texts, plain)             # and the argument matters: another text than without it

    def test_tokens_is_the_number_of_new_tokens_also_past_the_block_size(self):
        ids = self.ids_here(PROMPTS[0], tokens=40)
        self.assertEqual(len(ids), len(self.tok.encode(PROMPTS[0]).ids) + 40)     # none of them is the separator
        self.assertEqual(self.texts("long"), [self.sampled_here(PROMPTS[0], tokens=40)])
        self.assertNotEqual(self.tok.decode(ids[-1:]), "")    # the last token is visible: one token fewer is another text

    def test_the_defaults_are_four_prompts_and_at_most_200_tokens(self):
        prompts = ["Türkiye,", "Bilim insanları", "The history of", "Scientists have"]
        self.assertEqual(self.texts("defaults"), [self.sampled_here(p, tokens=200) for p in prompts])

    def test_a_text_stops_at_the_end_of_the_document_and_shows_the_separator(self):
        only_eot = Arke0(self.cfg)
        only_eot.load_state_dict(torch.load(self.folder / "eot.pt", weights_only=True)["model"])
        want = self.sampled_here(PROMPTS[0], model=only_eot.eval().to(DEVICE))
        self.assertEqual(want, PROMPTS[0] + "\n" + EOT)       # one new token, the separator, on a line of its own
        self.assertEqual(self.texts("eot"), [want])

    def test_the_first_lines_name_the_device_the_config_and_this_checkpoints_own_val(self):
        lines = self.lines("plain")
        self.assertEqual(lines[0], f"device: {DEVICE} | config: {asdict(self.cfg)}")
        # the latest eval before this checkpoint was saved, not the best val of the run (2.0 at step 30)
        self.assertEqual(lines[1], "trained 45 steps, val loss 2.2500 (measured at step 40)")
        self.assertEqual(lines[2], RULE)

    def test_older_checkpoints_without_a_history_a_val_or_a_tokenizer_name_still_load(self):
        self.assertEqual(self.lines("no_history")[1], "trained 17 steps, val loss 3.5000 (measured at step 17)")
        self.assertEqual(self.lines("oldest")[1], "trained 9 steps, val loss 4.1250 (measured at step 9)")
        self.assertEqual(self.lines("no_val")[1], RULE)       # no val anywhere in the file: no such line
        for call in ("no_history", "oldest", "no_val"):       # "oldest" found its tokenizer under the old default name
            self.assertEqual(self.texts(call), [self.sampled_here(PROMPTS[0], tokens=2)])

    def test_a_top_k_above_the_vocabulary_and_an_empty_prompt_are_refused(self):
        r = self.results["top_k_above_vocab"]
        self.assertEqual(r.returncode, 2, r.stderr[-400:])
        self.assertIn("--top_k cannot be larger than the vocabulary (300 tokens)", r.stderr)
        r = self.results["empty_prompt"]
        self.assertEqual(r.returncode, 1, r.stderr[-400:])
        self.assertIn("a prompt must have at least one token", r.stderr)
        for call in ("top_k_above_vocab", "empty_prompt"):
            self.assertNotIn("Traceback", self.results[call].stderr)


if __name__ == "__main__":
    unittest.main()

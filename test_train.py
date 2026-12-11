"""Tests for train.py.

TestCheckpointGuard: a new run must not replace a checkpoint that is on disk. Every case runs train.py in a
temporary folder. The guard acts before any data is read, so no data, no GPU and no training is needed; a
run that gets past the guard fails right after it, on the missing data.
TestLearningRate checks the learning-rate schedule (get_lr) without running train.py at all.
TestTrainingLoop runs train.py from start to end: a tiny model on a tiny data folder built here, with CUDA
hidden, so on every machine it takes the CPU path (fp32, no torch.compile). The same training steps are
written out a second time in this file and the weights, the losses and the files are compared.

    .venv\\Scripts\\python.exe -m unittest test_train
"""
import ast
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from model import Arke0, Config
from test_measure import EN_WORDS, TR_WORDS, documents      # the made-up words of the measuring tests
from textclean import EOT

REPO = Path(__file__).parent


class TestCheckpointGuard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        for name in ("train.py", "model.py"):
            shutil.copy(REPO / name, self.folder / name)

    def tearDown(self):
        self.tmp.cleanup()

    def train(self, *args):
        return subprocess.run([sys.executable, "train.py", *args], cwd=self.folder,
                              capture_output=True, text=True, encoding="utf-8", errors="replace")

    def trained(self, name):
        """A stand-in for a trained checkpoint: the guard only looks at whether the file exists."""
        path = self.folder / name
        path.parent.mkdir(exist_ok=True)                   # "runs/x.json" needs the folder "runs" first
        path.write_bytes(b"a trained model")
        return path

    def assert_stopped_by_guard(self, result):
        self.assertEqual(result.returncode, 2)
        self.assertIn("is taken", result.stderr)

    def assert_passed_guard(self, result):
        self.assertNotIn("is taken", result.stderr)
        self.assertEqual(result.returncode, 2)
        self.assertIn("data/meta.json is not on disk", result.stderr)   # it went on and stopped at the missing data folder
        self.assertNotIn("Traceback", result.stderr)

    def test_stops_when_the_best_checkpoint_is_on_disk(self):
        ckpt = self.trained("x.pt")
        self.assert_stopped_by_guard(self.train("--name", "x"))
        self.assertEqual(ckpt.read_bytes(), b"a trained model")

    def test_stops_when_only_the_last_checkpoint_is_on_disk(self):
        ckpt = self.trained("x_last.pt")
        self.assert_stopped_by_guard(self.train("--name", "x"))
        self.assertEqual(ckpt.read_bytes(), b"a trained model")

    def test_stops_when_only_the_run_log_is_on_disk(self):
        log = self.trained("runs/x.json")                  # the checkpoints were deleted, the log was kept for the plots
        result = self.train("--name", "x")
        self.assert_stopped_by_guard(result)
        self.assertIn("runs/x.json on disk", result.stderr)
        self.assertEqual(log.read_bytes(), b"a trained model")

    def test_a_free_name_passes(self):
        self.trained("x.pt")
        self.assert_passed_guard(self.train("--name", "y"))

    def test_overwrite_passes_and_deletes_nothing_when_the_run_cannot_start(self):
        files = [self.trained(name) for name in ("x.pt", "x_last.pt", "runs/x.json")]
        self.assert_passed_guard(self.train("--name", "x", "--overwrite"))
        for f in files:                                    # the data folder is missing: the old run is still there
            self.assertEqual(f.read_bytes(), b"a trained model", f.name)

    def test_resume_without_a_checkpoint_says_what_is_missing(self):
        result = self.train("--name", "x", "--resume")
        self.assertEqual(result.returncode, 2)
        self.assertIn("x_last.pt", result.stderr)
        self.assertIn("not on disk", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_resume_and_overwrite_together_are_refused(self):
        self.trained("x_last.pt")
        result = self.train("--name", "x", "--resume", "--overwrite")
        self.assertEqual(result.returncode, 2)
        self.assertIn("pass only one of them", result.stderr)


def load_get_lr(warmup, max_iters, max_lr, min_lr):
    """train.py's get_lr, with the four settings it reads set to the given values.
    train.py cannot be imported here: an import runs the whole script, which parses the command line and
    needs data and a GPU. So train.py is read as text. ast.parse reads the text into a tree of its
    statements without running any of them, and .body is the list of the top-level ones. We look for the
    statement "def get_lr" in that list, take its lines out of the text and run only those with exec.
    get_lr looks up warmup, max_iters, max_lr, min_lr and math by name when it is called; exec gives it
    the dictionary `names` to look them up in."""
    source = (REPO / "train.py").read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name == "get_lr":
            names = {"math": math, "warmup": warmup, "max_iters": max_iters, "max_lr": max_lr, "min_lr": min_lr}
            exec(ast.get_source_segment(source, node), names)      # runs the "def": names["get_lr"] now exists
            return names["get_lr"]
    raise AssertionError("train.py has no function named get_lr")


class TestLearningRate(unittest.TestCase):
    def setUp(self):
        # easy numbers instead of train.py's (warmup 200, 6e-4 down to 6e-5): the shape is what is tested
        self.get_lr = load_get_lr(warmup=4, max_iters=20, max_lr=1.0, min_lr=0.1)

    def test_first_step(self):
        self.assertAlmostEqual(self.get_lr(0), 0.25)      # a quarter of max_lr, not 0: step 0 trains too

    def test_warmup_ends_at_max_lr_and_the_decay_starts_there(self):
        self.assertAlmostEqual(self.get_lr(3), 1.0)       # last warmup step
        self.assertAlmostEqual(self.get_lr(4), 1.0)       # first step of the cosine decay

    def test_never_above_max_lr(self):
        for it in range(21):
            self.assertLessEqual(self.get_lr(it), 1.0, f"step {it}")

    def test_halfway_through_the_decay(self):
        self.assertAlmostEqual(self.get_lr(12), 0.55)     # step 12 is the middle of 4..20: halfway from 1.0 to 0.1

    def test_the_decay_is_a_cosine(self):
        # a quarter of the way (step 8) a straight line from 1.0 to 0.1 would be at 0.775; a cosine falls slowly first
        self.assertAlmostEqual(self.get_lr(8), 0.8682, places=4)

    def test_last_step_is_min_lr(self):
        self.assertAlmostEqual(self.get_lr(20), 0.1)

    def test_max_iters_equal_to_warmup(self):
        # the decay would divide by max_iters - warmup = 0 here; get_lr has to return min_lr before that
        get_lr = load_get_lr(warmup=4, max_iters=4, max_lr=1.0, min_lr=0.1)
        self.assertAlmostEqual(get_lr(3), 1.0)
        self.assertAlmostEqual(get_lr(4), 0.1)


# the tiny run: 40 steps, an eval and a save every 10
T, B, STEPS, EVERY = 16, 4, 40, 10            # block_size, batch_size, --max-iters, --eval-every and --save-every
SIZE = dict(n_layer=2, n_embd=32, n_head=2)
ARGS = ["--data", "data", "--block_size", str(T), "--batch_size", str(B), "--max-iters", str(STEPS),
        "--eval-every", str(EVERY), "--save-every", str(EVERY)] + [x for k, v in SIZE.items() for x in (f"--{k}", str(v))]
NOTE = "note: no CUDA found, training on the CPU in fp32 without torch.compile"
SETS = ("train", "val", "val_tr", "val_en")
# train.py's settings that have no argument
WARMUP, MAX_LR, MIN_LR = 200, 6e-4, 6e-5
ODD = 35                                      # --max-iters of the run whose last step is not a multiple of EVERY


class TestTrainingLoop(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = folder = Path(cls.tmp.name)
        for name in ("train.py", "model.py"):
            shutil.copy(REPO / name, folder / name)

        # the data folder, as data_prep.py leaves it: token files (uint16), the tokenizer and meta.json
        val = {"tr": documents(TR_WORDS), "en": documents(EN_WORDS)}
        train = [" ".join(d.split()[::-1]) for d in val["tr"] + val["en"]] * 3      # other text than val: the words backwards
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.train_from_iterator(train, trainers.BpeTrainer(vocab_size=300, special_tokens=[EOT], show_progress=False,
                                                           initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
        eot = tok.token_to_id(EOT)

        def ids_of(docs):                     # every document ends with <|endoftext|>
            return np.array([i for d in docs for i in tok.encode(d).ids + [eot]], dtype=np.uint16)

        cls.data = {"train": ids_of(train), "val_tr": ids_of(val["tr"]), "val_en": ids_of(val["en"])}
        cls.data["val"] = np.concatenate([cls.data["val_tr"], cls.data["val_en"]])
        cls.meta = {"vocab_size": tok.get_vocab_size(), "tokenizer": "bpe_tiny.json",
                    "val_sources": {lang: {"tokens": len(cls.data[f"val_{lang}"]), "chars": sum(len(d) for d in docs)}
                                    for lang, docs in val.items()}}
        (folder / "data").mkdir()
        tok.save(str(folder / "data" / "bpe_tiny.json"))
        (folder / "data" / "meta.json").write_text(json.dumps(cls.meta), encoding="utf-8")
        for name, ids in cls.data.items():
            ids.tofile(folder / "data" / f"{name}.bin")

        # an older run under the name "ow", for the run that starts over with --overwrite
        (folder / "runs").mkdir()
        for name in ("ow.pt", "ow_last.pt", "runs/ow.json"):
            (folder / name).write_bytes(b"an older run")

        cls.until = f"{datetime.now() - timedelta(minutes=2):%H:%M}"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")     # no CUDA for train.py, also on a machine that has it

        cls.env = env

        def run(args):
            return subprocess.run([sys.executable, "train.py", *args], cwd=folder, env=env, capture_output=True,
                                  text=True, encoding="utf-8", errors="replace", timeout=600)
        cls.run_train = staticmethod(run)

        def chain(*calls):                    # runs that need each other's files, one after the other
            return [run(c) for c in calls]

        jobs = {
            "full": [["--name", "full"] + ARGS],                                    # dropout 0.2, Config's default
            # the same run, stopped at step 20, continued by a session whose time is up at once, and continued
            # again (the two extra arguments of the last call are not used: a resume takes them from the checkpoint)
            "part": [["--name", "part", "--stop-at", "20"] + ARGS,
                     ["--name", "part", "--resume", "--hours", "0"],
                     ["--name", "part", "--resume", "--max-iters", "999", "--seed", "5"]],
            # half-length windows for the first 30 steps; stopped inside them and continued
            "warm": [["--name", "warm", "--dropout", "0", "--seq-warmup", "30", "--stop-at", "20"] + ARGS,
                     ["--name", "warm", "--resume"]],
            "late": [["--name", "late", "--hours", "0"] + ARGS],                    # its time is up before the first step
            # the same run as "full", with 36 ms of time: that is over during the first eval, so the run stops
            # at step 1 (a faster machine gets a few steps further), saves and is then continued
            "timed": [["--name", "timed", "--hours", "0.00001"] + ARGS, ["--name", "timed", "--resume"]],
            # 35 steps with an eval every 10: the last step is not a multiple of --eval-every (the later
            # --max-iters replaces the one in ARGS)
            # It also gets a clock time to stop at: two minutes ago, which train.py reads as tomorrow's,
            # so the run is over long before it.
            "odd": [["--name", "odd", "--until", cls.until] + ARGS + ["--max-iters", str(ODD)]],
            # starts over under a name that is taken, and stops before its first save at step 10
            "ow": [["--name", "ow", "--overwrite", "--stop-at", "5"] + ARGS],
            # 50 batches of 4096 windows do not fit in the tiny files
            "few": [["--name", "few"] + ARGS + ["--batch_size", "4096"]],
        }
        with ThreadPoolExecutor(max_workers=5) as pool:
            cls.results = dict(zip(jobs, pool.map(lambda calls: chain(*calls), jobs.values())))
        cls.reference = {}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    # --- the same training, written out a second time ---

    def eval_loss(self, model, ids):
        """train.py's estimate_loss for one file: 50 batches of windows spread evenly over the file,
        the same at every eval, and the mean of the 50 batch losses."""
        step = (len(ids) - T - 1) // (50 * B)
        starts = [i * step for i in range(50 * B)]
        losses = []
        for b in range(50):
            buf = torch.from_numpy(np.stack([ids[i:i + T + 1] for i in starts[b * B:(b + 1) * B]]).astype(np.int64))
            losses.append(model(buf[:, :-1].contiguous(), buf[:, 1:].contiguous())[1].item())
        return torch.tensor(losses).mean().item()

    def trained_here(self, dropout=0.2, seq_warmup=0, steps=STEPS):
        """The model, the optimizer and the evals after `steps` steps of train.py's recipe: seed 1337, AdamW
        (betas 0.9 / 0.95, weight decay 0.1), a learning rate that rises linearly (40 steps are inside the
        warmup), gradients clipped to norm 1, random windows of the train file. With seq_warmup the first
        steps take half-length windows, twice as many. An eval every EVERY steps and one after the last step."""
        key = (dropout, seq_warmup, steps)
        if key in self.reference:
            return self.reference[key]
        ids = self.data["train"]
        torch.manual_seed(1337)
        model = Arke0(Config(vocab_size=self.meta["vocab_size"], block_size=T, dropout=dropout, **SIZE))
        opt = torch.optim.AdamW(model.parameters(), lr=MAX_LR, betas=(0.9, 0.95), weight_decay=0.1)
        evals = {}
        for it in range(steps + 1):
            lr = MAX_LR * (it + 1) / WARMUP
            for group in opt.param_groups:
                group["lr"] = lr
            if it % EVERY == 0 or it == steps:
                model.eval()
                with torch.no_grad():
                    evals[it] = {name: self.eval_loss(model, self.data[name]) for name in SETS}
                evals[it]["lr"] = lr
                model.train()
            if it == steps:
                break
            t, b = (T // 2, 2 * B) if it < seq_warmup else (T, B)
            starts = torch.randint(len(ids) - t - 1, (b,)).tolist()
            buf = torch.from_numpy(np.stack([ids[i:i + t + 1] for i in starts]).astype(np.int64))
            loss = model(buf[:, :-1].contiguous(), buf[:, 1:].contiguous())[1]
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        self.reference[key] = model, opt, evals
        return self.reference[key]

    # --- helpers ---

    def load(self, name):
        return torch.load(self.folder / name, map_location="cpu", weights_only=True)

    def output(self, job, i=0):
        r = self.results[job][i]
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        return r.stdout

    def assert_same_weights(self, state, model, places=6):
        """The saved weights against a model trained in this file, to `places` decimals (the weights are
        around 0.02 and one training step moves them by about the learning rate, 1e-5 to 1e-4)."""
        want = model.state_dict()
        self.assertEqual(list(state), list(want))
        for name in want:
            diff = (state[name] - want[name]).abs().max().item()
            self.assertLess(diff, 10 ** -places, name)

    def without_clock(self, history):
        """The evals without the two entries that depend on how fast the machine was."""
        return [{k: v for k, v in h.items() if k not in ("time", "tok_s")} for h in history]

    # --- the tests ---

    def test_the_first_line_says_that_this_is_the_cpu_path(self):
        for job, runs in self.results.items():
            for i in range(len(runs)):
                if (job, i) in (("timed", 1), ("few", 0)):   # may have had nothing to continue / is refused: own tests
                    continue
                with self.subTest(job=job, run=i):
                    self.assertTrue(self.output(job, i).startswith(NOTE), self.output(job, i)[:200])
        self.assertIn("compile: False", self.output("full"))

    def test_the_weights_are_those_of_the_same_steps_written_out_here(self):
        model, opt, _ = self.trained_here()
        ckpt = self.load("full_last.pt")
        self.assert_same_weights(ckpt["model"], model)
        # AdamW's two moving averages of every parameter, and its step counter
        saved, here = ckpt["optimizer"]["state"], opt.state_dict()["state"]
        self.assertEqual(len(saved), len(here))
        for i in here:
            self.assertEqual(saved[i]["step"].item(), STEPS)
            for avg in ("exp_avg", "exp_avg_sq"):
                self.assertLess((saved[i][avg] - here[i][avg]).abs().max().item(), 1e-6, f"{avg} of parameter {i}")

    def test_the_evals_are_the_losses_on_the_same_windows_at_every_eval(self):
        _, _, evals = self.trained_here()
        history = self.load("full_last.pt")["history"]
        self.assertEqual([h["step"] for h in history], list(range(0, STEPS + 1, EVERY)))
        for h in history:
            for name in SETS + ("lr",):
                self.assertAlmostEqual(h[name], evals[h["step"]][name], places=5, msg=f"step {h['step']}, {name}")
            self.assertGreaterEqual(h["time"], 0)
        # the printed line: the same numbers, and the loss per character of each language
        chars = {lang: v["tokens"] / v["chars"] for lang, v in self.meta["val_sources"].items()}
        for h in history:
            e = evals[h["step"]]
            line = (f"step {h['step']:5d} | train {e['train']:.4f} | val {e['val']:.4f} | tr {e['val_tr'] * chars['tr']:.3f}/ch "
                    f"| en {e['val_en'] * chars['en']:.3f}/ch | lr {e['lr']:.1e} |")
            self.assertIn(line, self.output("full"))

    def test_a_run_stopped_on_the_way_continues_to_the_same_weights_bit_for_bit(self):
        _, _, evals = self.trained_here()
        self.assertIn("--stop-at 20: quitting without finishing", self.output("part", 0))
        # it stopped before the eval of step 20: the best val so far is that of step 10
        resumed = f"resumed part_last.pt at step 20 | best val {evals[10]['val']:.4f}"
        # the session without time stops where it started and leaves the checkpoint as it is for the next one
        self.assertIn(resumed, self.output("part", 1))
        self.assertIn(f"stopped at step 20/{STEPS}, continue with: train.py --name part --resume", self.output("part", 1))
        self.assertIn(resumed, self.output("part", 2))
        self.assert_same_run("part")
        # the last call asked for 999 steps and another seed: neither is used, and the run says so
        self.assertIn("note: --resume takes --seed, --max-iters from the checkpoint, not from the command line",
                      self.output("part", 2))
        self.assertNotIn("note: --resume takes", self.output("warm", 1))        # a plain --resume has nothing to say

    def assert_same_run(self, other):
        """Every file of the run `other` holds what the files of the uninterrupted run "full" hold."""
        for name in ("_last.pt", ".pt"):
            full, part = self.load("full" + name), self.load(other + name)
            for k in full["model"]:
                self.assertTrue(torch.equal(full["model"][k], part["model"][k]), k)
            for i, state in full["optimizer"]["state"].items():
                for k in state:
                    self.assertTrue(torch.equal(state[k], part["optimizer"]["state"][i][k]), f"{k} of parameter {i}")
            self.assertTrue(torch.equal(full["rng"]["cpu"], part["rng"]["cpu"]))     # the next batch would be the same too
            self.assertEqual(self.without_clock(full["history"]), self.without_clock(part["history"]))
            for k in ("step", "best_val", "config", "train", "data", "tokenizer"):
                self.assertEqual(full[k], part[k], k)
        # the clock goes on where the first session stopped: no eval is earlier than the one before it
        times = [h["time"] for h in part["history"]]
        self.assertEqual(times, sorted(times))
        logs = [json.loads((self.folder / "runs" / f"{name}.json").read_text(encoding="utf-8")) for name in ("full", other)]
        for log in logs:
            log["history"] = self.without_clock(log["history"])
            del log["name"], log["train_time"]
        self.assertEqual(*logs)

    def test_a_run_whose_time_ran_out_on_the_way_saves_there_and_continues_bit_for_bit(self):
        out = self.results["timed"][0].stdout
        stopped = re.search(rf"stopped at step (\d+)/{STEPS}, continue with: train.py --name timed --resume", out)
        if not stopped or stopped[1] == "0":
            self.skipTest("the 36 ms were over before step 1 or after the last step on this machine: nothing to continue")
        at = int(stopped[1])
        self.assertIn(f"resumed timed_last.pt at step {at} | best val ", self.output("timed", 1))
        self.assert_same_run("timed")

    def test_the_checkpoint_holds_what_a_resume_and_sample_py_read(self):
        ckpt = self.load("full_last.pt")
        self.assertEqual(sorted(ckpt), sorted(["model", "optimizer", "config", "tokenizer", "data", "step", "best_val",
                                               "train", "history", "elapsed", "rng"]))
        self.assertEqual(ckpt["step"], STEPS)
        self.assertEqual(ckpt["config"], asdict(Config(vocab_size=self.meta["vocab_size"], block_size=T, **SIZE)))
        self.assertEqual((ckpt["tokenizer"], ckpt["data"]), ("bpe_tiny.json", "data"))
        self.assertEqual(ckpt["train"], dict(batch_size=B, max_iters=STEPS, warmup=WARMUP, max_lr=MAX_LR, min_lr=MIN_LR,
                                             eval_every=EVERY, save_every=EVERY, deterministic=False, seq_warmup=0))
        self.assertEqual(list(ckpt["rng"]), ["cpu"])              # no CUDA generator on this path
        self.assertEqual(ckpt["best_val"], min(h["val"] for h in ckpt["history"]))
        self.assertGreater(ckpt["elapsed"], 0)

    def test_the_best_checkpoint_is_the_model_at_the_eval_with_the_lowest_val(self):
        model, _, evals = self.trained_here()
        best_step = min(evals, key=lambda it: evals[it]["val"])
        self.assertEqual(best_step, STEPS)                        # in this run the loss falls at every eval
        best = self.load("full.pt")
        self.assertEqual(best["step"], best_step)
        self.assertAlmostEqual(best["best_val"], evals[best_step]["val"], places=5)
        self.assert_same_weights(best["model"], model)
        self.assertIn(f"saved: full_last.pt | best: full.pt (val {evals[best_step]['val']:.4f})", self.output("full"))

    def test_the_run_log_holds_the_settings_and_every_eval(self):
        model, _, _ = self.trained_here()
        ckpt = self.load("full_last.pt")
        log = json.loads((self.folder / "runs" / "full.json").read_text(encoding="utf-8"))
        n_params = sum(p.numel() for p in model.parameters())
        self.assertEqual(self.without_clock(log.pop("history")), self.without_clock(ckpt["history"]))
        self.assertGreater(log.pop("train_time"), 0)
        self.assertEqual(log, {"name": "full", "config": ckpt["config"], "data": "data", "params": n_params,
                               "params_non_emb": n_params - (self.meta["vocab_size"] + T) * SIZE["n_embd"],
                               "batch_size": B, "max_iters": STEPS, "max_lr": MAX_LR, "deterministic": False,
                               "seq_warmup": 0, "best_val": ckpt["best_val"]})
        self.assertIn("log: ", self.output("full"))

    def test_seq_warmup_trains_on_half_windows_twice_as_many_for_its_first_steps(self):
        for i in (0, 1):                      # the run was stopped at step 20, inside the warmup, and continued
            self.assertIn(f"batch: {B} x {T} tokens | seq warmup: {2 * B} x {T // 2} for the first 30 steps", self.output("warm", i))
        ckpt = self.load("warm_last.pt")
        self.assertEqual(ckpt["train"]["seq_warmup"], 30)
        self.assert_same_weights(ckpt["model"], self.trained_here(dropout=0.0, seq_warmup=30)[0])
        # and the comparison can tell: the same run without the warmup ends at other weights
        plain = self.trained_here(dropout=0.0)[0].state_dict()
        self.assertGreater(max((ckpt["model"][k] - plain[k]).abs().max().item() for k in plain), 1e-4)

    def test_the_sample_at_the_end_is_written_after_the_files(self):
        out = self.output("full")
        self.assertLess(out.index("saved: full_last.pt"), out.index("--- Arke speaks ---"))
        self.assertNotIn("Traceback", self.results["full"][0].stderr)

    def test_a_run_whose_time_is_up_stops_before_the_first_step_and_writes_its_log(self):
        out = self.output("late")
        self.assertIn("this session stops at ", out)
        self.assertIn(f"stopped at step 0/{STEPS}, continue with: train.py --name late --resume", out)
        self.assertNotIn("step     0 |", out)                     # no eval, no training step
        self.assertEqual(json.loads((self.folder / "runs" / "late.json").read_text(encoding="utf-8"))["history"], [])
        self.assertFalse((self.folder / "late.pt").exists())
        self.assertFalse((self.folder / "late_last.pt").exists())

    def test_a_checkpoint_from_the_gpu_is_not_continued_on_the_cpu(self):
        ckpt = self.load("full_last.pt")
        ckpt["step"], ckpt["history"] = 30, ckpt["history"][:3]   # as saved at step 30: a finished run is refused earlier
        ckpt["rng"]["cuda"] = ckpt["rng"]["cpu"]                  # a GPU run saves the CUDA generator too
        torch.save(ckpt, self.folder / "gpu_last.pt")
        r = self.run_train(["--name", "gpu", "--resume"])
        self.assertEqual(r.returncode, 2, r.stderr[-400:])
        self.assertIn("gpu_last.pt was trained on the GPU and this machine would continue it on the CPU", r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_the_last_step_is_evaluated_when_it_is_not_a_multiple_of_eval_every(self):
        model, _, evals = self.trained_here(steps=ODD)
        out = self.output("odd")
        last = self.load("odd_last.pt")
        self.assertEqual([h["step"] for h in last["history"]], [0, 10, 20, 30, ODD])
        for h in last["history"]:
            for name in SETS + ("lr",):
                self.assertAlmostEqual(h[name], evals[h["step"]][name], places=5, msg=f"step {h['step']}, {name}")
        # the speed of the last five steps was measured too: a number of its own, not the one of the eval before
        speeds = [h["tok_s"] for h in last["history"]]
        self.assertGreater(speeds[-1], 0)
        self.assertNotEqual(speeds[-1], speeds[-2])
        # --until: the session would stop at the time given, hour and minute in place
        self.assertRegex(out, rf"this session stops at \d\d\.\d\d {self.until}\n")
        self.assertIn(f"step {ODD:5d} | train {evals[ODD]['train']:.4f} | val {evals[ODD]['val']:.4f} |", out)
        self.assert_same_weights(last["model"], model)
        # the loss still falls, so the best checkpoint is the finished model, not the one of step 30
        best = self.load("odd.pt")
        self.assertEqual(best["step"], ODD)
        self.assert_same_weights(best["model"], model)
        self.assertIn(f"saved: odd_last.pt | best: odd.pt (val {evals[ODD]['val']:.4f})", out)
        log = json.loads((self.folder / "runs" / "odd.json").read_text(encoding="utf-8"))
        self.assertEqual([h["step"] for h in log["history"]], [0, 10, 20, 30, ODD])

    def test_a_finished_run_is_not_continued_and_its_files_stay_as_they_are(self):
        files = [self.folder / name for name in ("full_last.pt", "full.pt", "runs/full.json")]
        before = [f.read_bytes() for f in files]
        r = self.run_train(["--name", "full", "--resume"])
        self.assertEqual(r.returncode, 2, r.stderr[-400:])
        self.assertIn(f"full_last.pt is a finished run (step {STEPS} of {STEPS}): nothing to continue", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertEqual([f.read_bytes() for f in files], before)

    def test_a_run_that_ended_without_the_eval_of_its_last_step_gets_it_from_a_resume(self):
        # as train.py left such a run before it evaluated the last step: at step 35, the last eval at step 30
        odd = self.load("odd_last.pt")
        old = dict(odd, history=odd["history"][:-1], best_val=min(h["val"] for h in odd["history"][:-1]))
        torch.save(old, self.folder / "old_last.pt")
        r = self.run_train(["--name", "old", "--resume"])
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        self.assertIn(f"resumed old_last.pt at step {ODD} | best val {old['best_val']:.4f}", r.stdout)
        new = self.load("old_last.pt")
        self.assertEqual(self.without_clock(new["history"]), self.without_clock(odd["history"]))   # step 35 once, the same losses
        self.assertEqual((new["step"], new["best_val"]), (ODD, odd["best_val"]))
        for k in odd["model"]:                                    # no training step was added
            self.assertTrue(torch.equal(new["model"][k], odd["model"][k]), k)
        self.assertEqual(self.load("old.pt")["step"], ODD)        # and it is the best model of the run

    def test_overwrite_removes_the_old_run_before_the_first_save(self):
        self.assertIn("--stop-at 5: quitting without finishing", self.output("ow"))
        # stopped before its first save: what is on disk is the new run alone, an untrained best model
        self.assertFalse((self.folder / "ow_last.pt").exists())   # a --resume cannot pick up the older run
        self.assertFalse((self.folder / "runs" / "ow.json").exists())
        new = self.load("ow.pt")
        self.assertEqual((new["step"], [h["step"] for h in new["history"]]), (0, [0]))
        r = self.run_train(["--name", "ow", "--resume"])
        self.assertEqual(r.returncode, 2, r.stderr[-400:])
        self.assertIn("ow_last.pt, and that file is not on disk", r.stderr)

    def test_files_too_short_for_the_eval_windows_are_refused_before_anything_is_written(self):
        r = self.results["few"][0]
        self.assertEqual(r.returncode, 2, r.stderr[-400:])
        self.assertTrue(r.stdout.startswith(NOTE), r.stdout[:200])
        need = 50 * 4096 + T + 1
        self.assertIn(f"too little data for 4096 x {T} windows: train.bin ({len(self.data['train']):,} tokens), ", r.stderr)
        self.assertIn(f"a file needs {need:,} tokens", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        for name in ("few.pt", "few_last.pt", "runs/few.json"):
            self.assertFalse((self.folder / name).exists(), name)
        # the real run is on the other side of the limit: its shortest file has room for the windows
        self.assertGreaterEqual(min(len(ids) for ids in self.data.values()), 50 * B + T + 1)

    @unittest.skipIf(os.name == "nt", "Ctrl+C can only be sent to a process with a console of its own on Windows")
    def test_ctrl_c_saves_at_the_next_step_and_the_run_continues_from_there(self):
        # a run far too long to finish; PYTHONUNBUFFERED: every line arrives here when it is printed
        args = ["--name", "ctrlc"] + ARGS + ["--max-iters", "2000"]
        p = subprocess.Popen([sys.executable, "train.py", *args], cwd=self.folder, text=True, encoding="utf-8",
                             errors="replace", env=dict(self.env, PYTHONUNBUFFERED="1"),
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            first = []
            for line in p.stdout:
                first.append(line)
                if line.startswith("step     0 |"):               # the first eval is printed: the loop is running
                    p.send_signal(signal.SIGINT)                  # what Ctrl+C sends
                    break
            rest, err = p.communicate(timeout=120)
        finally:
            p.kill()
        out = "".join(first) + rest
        self.assertEqual(p.returncode, 0, err[-800:])
        self.assertIn("Ctrl+C: saving and stopping at the next step", out)
        stopped = re.search(r"stopped at step (\d+)/2000, continue with: train.py --name ctrlc --resume", out)
        self.assertTrue(stopped, out[-400:])
        at = int(stopped[1])
        self.assertGreater(at, 0)                                 # the signal came after step 0 had started
        self.assertLess(at, WARMUP, "this machine got past the warmup: the reference below only knows the warmup")
        # the file holds the model after exactly that many steps
        last = self.load("ctrlc_last.pt")
        self.assertEqual((last["step"], last["train"]["max_iters"]), (at, 2000))
        self.assert_same_weights(last["model"], self.trained_here(steps=at)[0])
        log = json.loads((self.folder / "runs" / "ctrlc.json").read_text(encoding="utf-8"))
        self.assertEqual([h["step"] for h in log["history"]], list(range(0, at, EVERY)))
        # and a --resume starts there (its time is up at once, so it stops there again)
        r = self.run_train(["--name", "ctrlc", "--resume", "--hours", "0"])
        self.assertEqual(r.returncode, 0, r.stderr[-400:])
        self.assertIn(f"resumed ctrlc_last.pt at step {at} | best val ", r.stdout)
        self.assertIn(f"stopped at step {at}/2000", r.stdout)


if __name__ == "__main__":
    unittest.main()

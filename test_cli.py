"""Tests for the command lines of the scripts.

Every script that takes arguments must answer --help, and arguments that cannot work must be refused
with a message before anything is loaded. The scripts run as copies in an empty temporary folder:
there are no data files and no checkpoints next to them, so whatever a script does, it cannot touch
the real ones. (A script without arguments, such as count_junk.py, starts working as soon as it
runs. Never try --help on those in the repository itself.)

Some scripts must also refuse to replace a file that is already on disk. For those cases the
temporary folder gets a few empty files with the names in TAKEN; the scripts only look whether
they are there.

plot_scaling.py and plot_seq_warmup.py read run logs: the temporary folder gets a few made-up ones in
runs/ (LOGS and WARM_LOGS), finished and stopped on the way.

    .venv\\Scripts\\python.exe -m unittest test_cli
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parent
SCRIPTS = ["train.py", "sample.py", "sample_stats.py", "quantize.py", "blind_pairs.py", "data_prep.py",
           "data_download.py", "plot_scaling.py", "plot_seq_warmup.py", "tokenizer_bpe.py"]     # the scripts that take arguments
IMPORTED = ["model.py", "textclean.py"]                                      # what they import from the repo
# empty files that are "already on disk" in the temporary folder, for the scripts that must not replace them
TAKEN = ["taken.pt", "key.json", "taken/pairs.txt", "data/bpe.pt"]

# script, arguments, a piece of the message the script must give
REFUSED = [
    ("train.py", ["--eval-every", "0"], "--eval-every must be at least 1"),
    ("train.py", ["--save-every", "0"], "--save-every must be at least 1"),
    ("train.py", ["--batch_size", "0"], "--batch_size must be at least 1"),
    ("train.py", ["--max-iters", "-1"], "--max-iters must be at least 0"),
    ("train.py", ["--n_embd", "100", "--n_head", "3"], "must be a multiple of --n_head (3)"),
    ("train.py", ["--dropout", "1"], "at least 0 and below 1"),
    ("train.py", ["--hours", "-1"], "--hours must be at least 0"),
    ("train.py", ["--until", "8"], "'8' is not a clock time like 08:00"),
    ("train.py", ["--until", "24:00"], "'24:00' is not a clock time like 08:00"),
    ("train.py", [], "data/meta.json is not on disk"),                     # no data folder next to the copy
    ("sample.py", [], "arke0_bpe.pt is not on disk"),                       # no checkpoint next to the copy
    ("sample.py", ["--temperature", "0"], "--temperature must be above 0"),
    ("sample.py", ["--top_p", "1.5"], "--top_p must be above 0 and at most 1"),
    ("sample.py", ["--repetition_penalty", "0"], "--repetition_penalty must be above 0"),
    ("sample.py", ["--top_k", "-1"], "--top_k must be 0 (off) or a positive number"),
    ("sample.py", ["--tokens", "0"], "--tokens must be at least 1"),
    ("sample_stats.py", ["--temperature", "0"], "--temperature must be above 0"),
    ("sample_stats.py", ["--top_k", "-3"], "--top_k must be 0 (off) or a positive number"),
    ("sample_stats.py", ["--n", "0"], "--n and --batch must be at least 1"),
    ("sample_stats.py", ["--batch", "0"], "--n and --batch must be at least 1"),
    ("sample_stats.py", ["--tokens", "-1"], "--tokens must be at least 0"),
    ("sample_stats.py", ["--n", "1", "--prompts", "a", "b"], "--n 1 is fewer than the 2 prompts"),
    ("quantize.py", ["--group", "0"], "--group must be at least 1"),
    # files that are not there: no checkpoint and no data folder next to the copies ("taken.pt" is an empty file)
    ("quantize.py", [], "arke0_web_last.pt is not on disk"),
    ("quantize.py", ["--load", "q4.pt"], "q4.pt is not on disk. --load reads a file written by --save"),
    ("quantize.py", ["--name", "taken", "--data", "nodata"], "nodata/meta.json is not on disk"),
    ("sample_stats.py", [], "not on disk: arke0_web_last.pt, arke0_clean_last.pt"),
    ("sample_stats.py", ["--names", "taken", "missing"], "not on disk: missing.pt."),
    ("sample_stats.py", ["--names", "taken", "--data", "nodata"], "nodata/meta.json is not on disk"),
    ("blind_pairs.py", [], "arke0_clean_last.pt is not on disk"),
    ("blind_pairs.py", ["--name", "taken", "--data", "nodata"], "nodata/meta.json is not on disk"),
    ("quantize.py", ["--sample", "--window", "128"], "--sample measures no loss"),
    ("quantize.py", ["--load", "x.pt", "--packed"], "--load takes everything from the file"),
    ("quantize.py", ["--packed"], "--packed only does 4-bit asym"),
    ("quantize.py", ["--save", "x.pt"], "--save needs --packed"),
    ("quantize.py", ["--bits", "12"], "--bits must be 16 (not quantized) or 2 to 8"),
    ("quantize.py", ["--bits", "16", "1"], "--bits must be 16 (not quantized) or 2 to 8"),
    ("quantize.py", ["--scheme", "asym", "--bits", "16", "4", "--packed", "--save", "taken.pt"],
     "taken.pt is already on disk"),
    ("quantize.py", ["--save", "taken.pt"], "--save needs --packed"),      # the older refusal still comes first
    ("blind_pairs.py", ["--n", "0"], "--n must be at least 1"),
    ("blind_pairs.py", ["--tokens", "0"], "--tokens must be at least 1"),
    ("blind_pairs.py", ["--score"], "key.json is not on disk"),             # the default --out has no key.json
    ("blind_pairs.py", ["--out", "."], "key.json already exists"),
    ("blind_pairs.py", ["--out", "taken"], "pairs.txt already exists"),
    ("blind_pairs.py", ["--score", "--out", ".", "--choices", "judge.txt"], "judge.txt is not on disk"),
    ("tokenizer_bpe.py", [], "data/bpe.pt is already on disk"),
    ("data_prep.py", ["--smoke", "--out", "v2"], "--smoke writes to data/prep_smoke"),
]

# run logs for plot_scaling.py: name, max_iters, the steps of its evals (train.py evaluates every 100 steps here)
LOGS = [
    ("done", 1000, range(0, 1001, 100)),       # the last eval is at max_iters
    ("odd", 1050, range(0, 1001, 100)),        # finished too: no further eval fits before step 1050
    ("half", 1000, range(0, 901, 100)),        # stopped one eval before the end
    ("empty", 1000, []),                       # stopped before the first eval
]
# the runs to draw, and what plot_scaling.py must say about the one that is not finished (None: it draws them)
PLOTS = [
    (["done", "odd"], None),
    (["done", "half"], "half is not finished: its last eval is at step 900 of 1000"),
    (["done", "empty"], "empty is not finished: it has no eval yet"),
]

# run logs for plot_seq_warmup.py: name and the step where the half-length windows end. Their evals are those of
# "done", and their val is that of "done" plus 0.05 - step / 10000: behind by 0.01 at step 400, ahead by 0.05 at 1000.
WARM_LOGS = [("warm", 300), ("warm_late", 5000)]
# --base, --warm, and what plot_seq_warmup.py must say: on stdout when it draws, on stderr when it stops
WARMUPS = [
    ("done", "warm", "switch at 300; first eval after it: 400 gap +0.0100; final 1000 gap -0.0500"),
    ("done", "warm_late", "done and warm_late have no eval in common after the switch at step 5000"),
    ("done", "odd", "odd has no seq_warmup in its run log"),
    ("done", "nowhere", "No run log for nowhere.json"),
]


def warmup_args(base, warm):
    return ["--base", base, "--warm", warm, "--out", f"seq_{warm}.png"]


def plot_args(runs):
    return ["--runs", *runs, "--out", runs[-1] + ".png"]


class TestCommandLines(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = folder = Path(cls.tmp.name)
        for name in SCRIPTS + IMPORTED + ["count_junk.py"]:
            shutil.copy(ROOT / name, folder / name)
        for name in TAKEN:
            (folder / name).parent.mkdir(exist_ok=True)      # "taken/pairs.txt" needs the folder "taken" first
            (folder / name).touch()                          # an empty file with that name
        (folder / "runs").mkdir()
        for i, (name, max_iters, steps) in enumerate(LOGS):  # the keys plot_scaling.py reads; the loss falls with the step
            history = [{"step": s, "train": 9 - s / 200, "val": 9.1 - s / 200} for s in steps]
            (folder / "runs" / f"{name}.json").write_text(json.dumps(
                {"name": name, "params": (i + 1) * 1_000_000, "params_non_emb": (i + 1) * 500_000,
                 "max_iters": max_iters, "train_time": 60.0, "history": history,
                 "config": {"block_size": 512}, "batch_size": 32}), encoding="utf-8")
        for name, switch in WARM_LOGS:
            history = [{"step": s, "val": 9.1 - s / 200 + 0.05 - s / 10000} for s in range(0, 1001, 100)]
            (folder / "runs" / f"{name}.json").write_text(json.dumps(
                {"name": name, "params": 1_000_000, "max_iters": 1000, "seq_warmup": switch, "history": history,
                 "config": {"block_size": 512}, "batch_size": 32}), encoding="utf-8")

        def run(call):
            script, args = call
            return subprocess.run([sys.executable, script, *args], cwd=folder, capture_output=True,
                                  text=True, encoding="utf-8", errors="replace", timeout=300,
                                  env=dict(os.environ, MPLBACKEND="Agg"))    # draw into a file, without a window system

        calls = ([(s, ["--help"]) for s in SCRIPTS] + [(s, a) for s, a, _ in REFUSED] + [("count_junk.py", [])]
                 + [("plot_scaling.py", plot_args(runs)) for runs, _ in PLOTS]
                 + [("plot_seq_warmup.py", warmup_args(base, warm)) for base, warm, _ in WARMUPS])
        with ThreadPoolExecutor(max_workers=8) as pool:      # each call starts a Python and imports torch: side by side
            results = list(pool.map(run, calls))
        cls.results = {(script, tuple(args)): r for (script, args), r in zip(calls, results)}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_every_script_answers_help(self):
        for script in SCRIPTS:
            with self.subTest(script=script):
                r = self.results[(script, ("--help",))]
                self.assertEqual(r.returncode, 0, r.stderr[-400:])
                self.assertIn("usage:", r.stdout)

    def test_arguments_that_cannot_work_are_refused_with_a_message(self):
        for script, args, message in REFUSED:
            with self.subTest(script=script, args=" ".join(args)):
                r = self.results[(script, tuple(args))]
                self.assertEqual(r.returncode, 2, r.stderr[-400:])     # argparse's exit code for a refused argument
                self.assertIn(message, r.stderr)
                self.assertNotIn("Traceback", r.stderr)                 # refused by the script, not crashed

    def test_count_junk_gets_as_far_as_looking_for_the_corpus(self):
        r = self.results[("count_junk.py", ())]      # it takes no arguments and reads data/mix.txt, which is not there
        self.assertEqual(r.returncode, 1, r.stderr[-400:])
        self.assertIn("Run data_download.py first", r.stdout)
        self.assertNotIn("Traceback", r.stderr)      # so its imports work

    def test_plot_scaling_draws_finished_runs_and_stops_at_one_that_is_not(self):
        for runs, said in PLOTS:
            with self.subTest(runs=" ".join(runs)):
                r = self.results[("plot_scaling.py", tuple(plot_args(runs)))]
                figure = self.folder / (runs[-1] + ".png")
                if said is None:
                    self.assertEqual(r.returncode, 0, r.stderr[-400:])
                    self.assertGreater(figure.stat().st_size, 0)
                else:
                    self.assertEqual(r.returncode, 1, r.stderr[-400:])
                    self.assertIn(said, r.stderr)
                    self.assertNotIn("Traceback", r.stderr)     # stopped by the script, not crashed
                    self.assertFalse(figure.exists())           # and nothing was drawn

    def test_plot_seq_warmup_draws_a_pair_and_stops_when_there_is_nothing_to_compare(self):
        for i, (base, warm, said) in enumerate(WARMUPS):
            with self.subTest(warm=warm):
                r = self.results[("plot_seq_warmup.py", tuple(warmup_args(base, warm)))]
                figure = self.folder / f"seq_{warm}.png"
                if i == 0:                                      # the pair that can be drawn
                    self.assertEqual(r.returncode, 0, r.stderr[-400:])
                    self.assertIn(said, r.stdout)
                    self.assertGreater(figure.stat().st_size, 0)
                else:
                    self.assertEqual(r.returncode, 1, r.stderr[-400:])
                    self.assertIn(said, r.stderr)
                    self.assertNotIn("Traceback", r.stderr)     # stopped by the script, not crashed
                    self.assertFalse(figure.exists())


if __name__ == "__main__":
    unittest.main()

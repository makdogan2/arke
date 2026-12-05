"""Tests for train.py's checkpoint guard: a new run must not replace a checkpoint that is on disk.
Every case runs train.py in a temporary folder. The guard acts before any data is read, so no data,
no GPU and no training is needed; a run that gets past the guard fails right after it, on the missing data.
TestLearningRate checks the learning-rate schedule (get_lr) without running train.py at all.

    .venv\\Scripts\\python.exe -m unittest test_train
"""
import ast
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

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
        path.write_bytes(b"a trained model")
        return path

    def assert_stopped_by_guard(self, result):
        self.assertEqual(result.returncode, 2)
        self.assertIn("is taken", result.stderr)

    def assert_passed_guard(self, result):
        self.assertNotIn("is taken", result.stderr)
        self.assertIn("meta.json", result.stderr)          # it went on and failed on the missing data folder

    def test_stops_when_the_best_checkpoint_is_on_disk(self):
        ckpt = self.trained("x.pt")
        self.assert_stopped_by_guard(self.train("--name", "x"))
        self.assertEqual(ckpt.read_bytes(), b"a trained model")

    def test_stops_when_only_the_last_checkpoint_is_on_disk(self):
        ckpt = self.trained("x_last.pt")
        self.assert_stopped_by_guard(self.train("--name", "x"))
        self.assertEqual(ckpt.read_bytes(), b"a trained model")

    def test_a_free_name_passes(self):
        self.trained("x.pt")
        self.assert_passed_guard(self.train("--name", "y"))

    def test_overwrite_passes(self):
        self.trained("x.pt")
        self.assert_passed_guard(self.train("--name", "x", "--overwrite"))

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


if __name__ == "__main__":
    unittest.main()

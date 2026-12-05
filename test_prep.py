"""Tests for data_prep.py: continuing after a crash, the duplicate filter, the tokenizer stamp, the .bin files.
Every case works in a temporary folder on a handful of short documents, with a tiny tokenizer that
data_prep.py trains on the spot. Nothing is downloaded, and data/ and logs/ are not touched.

    .venv\\Scripts\\python.exe -m unittest test_prep
"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

import data_prep
from textclean import EOT

# the names the tests replace on the imported data_prep module; tearDown puts the real ones back
REPLACED = ["DATA", "WIKI", "WIKI_SHARD_DOCS", "SOURCES", "WORKERS", "VOCAB_SIZE", "VAL_PER_MILLE", "run_tasks"]


def article(i):
    """A document the cleaning keeps as it is: over 500 characters, no line twice."""
    return "\n".join(f"Article {i}, line {k}: the river runs past the old town and the hills behind it."
                     for k in range(8))


class PrepCase(unittest.TestCase):
    """A temporary folder, and data_prep pointed at it instead of at data/."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.work = self.folder / "prep"
        (self.work / "clean").mkdir(parents=True)
        self.real = {name: getattr(data_prep, name) for name in REPLACED}
        data_prep.DATA = self.folder
        data_prep.SOURCES = {}             # no web source: stage_clean downloads nothing
        data_prep.WORKERS = 1

    def tearDown(self):
        for name, value in self.real.items():
            setattr(data_prep, name, value)
        self.tmp.cleanup()


class TestWikiResume(PrepCase):
    """Stage 1 on five articles in shards of two: wiki-000-0000, -0001 and -0002."""

    def setUp(self):
        super().setUp()
        self.articles = [article(i) for i in range(5)]
        data_prep.WIKI = self.folder / "mix.txt"
        data_prep.WIKI.write_text(EOT.join(self.articles), encoding="utf-8")
        data_prep.WIKI_SHARD_DOCS = 2

    def test_a_crash_after_the_first_saved_shard_does_not_lose_the_others(self):
        # The first shard is cleaned and saved as always, then the run dies before the other two start.
        # (Not by stopping a busy pool: once in a few hundred tries Python does not return from that.)
        def first_shard_then_crash(work, state, tasks, src, target=None):
            self.real["run_tasks"](work, state, tasks[:1], src, target)
            raise RuntimeError("simulated crash")

        data_prep.run_tasks = first_shard_then_crash
        with self.assertRaises(RuntimeError):
            data_prep.stage_clean(self.work, 1.0, None)
        data_prep.run_tasks = self.real["run_tasks"]
        self.assertEqual(list(data_prep.load_state(self.work)["shards"]), ["wiki-000-0000"])     # one of three

        state = data_prep.stage_clean(self.work, 1.0, None)                     # the same call again
        names = data_prep.shard_names(state, "wiki")
        self.assertEqual(names, ["wiki-000-0000", "wiki-000-0001", "wiki-000-0002"])
        docs = [d for name in names for d in data_prep.read_shard(self.work, name)]
        self.assertEqual(docs, self.articles)

    def test_only_the_shards_missing_from_the_state_are_cleaned(self):
        done = dict(src="wiki", docs=2, seen=2, bytes=1300, dropped={})
        data_prep.save_state(self.work, {"shards": {"wiki-000-0001": done}})
        handed_out = []

        def record(work, state, tasks, src, target=None):
            handed_out.extend(task["out"].name for task in tasks)

        data_prep.run_tasks = record
        data_prep.stage_clean(self.work, 1.0, None)
        self.assertEqual(handed_out, ["wiki-000-0000.txt", "wiki-000-0002.txt"])


TR = [f"Türkçe belge {i}: Ankara'da hava bugün güzel, şehir kalabalık ve yollar dolu." for i in range(6)]
EN = [f"English document {i}: the weather in the city is nice and the roads are full." for i in range(6)]
NEW = [f"Second shard, document {i}: something entirely different is written here." for i in range(3)]
# the second English shard repeats two documents of the first one, one of them in other case and spacing
SHARDS = {"tr-000-0000": TR,
          "en-000-0000": EN,
          "en-000-0001": [NEW[0], EN[1], NEW[1], "  " + EN[4].upper().replace(" ", "  "), NEW[2]]}
DEDUP_LINE = "dedup: dropped exact duplicates {'en': 2}"


class TestTokenize(PrepCase):
    """Stage 3 on three clean shards."""

    def setUp(self):
        super().setUp()
        self.state = {"shards": {}}
        for name, docs in SHARDS.items():
            (self.work / "clean" / f"{name}.txt").write_text(EOT.join(docs), encoding="utf-8")
            src = name[:2]                 # "tr" or "en"
            self.state["shards"][name] = dict(src=src, docs=len(docs), seen=len(docs), dropped={},
                                              bytes=sum(len(d.encode("utf-8")) for d in docs))
        data_prep.VAL_PER_MILLE = 500      # half of the documents to validation: at 1% it would stay empty
        self.tok_path = self.folder / "bpe.json"
        self.tok = self.train_tokenizer(300)

    def train_tokenizer(self, vocab_size):
        data_prep.VOCAB_SIZE = vocab_size
        return data_prep.stage_tokenizer(self.work, self.state, self.tok_path, 1_000_000)

    def tokenize(self, tok):
        """Run stage 3 and return the messages it logged."""
        with self.assertLogs("data_prep", level="INFO") as logs:
            data_prep.stage_tokenize(self.work, self.state, tok, self.tok_path)
        return [record.getMessage() for record in logs.records]

    def token_files(self):
        return {p.name: p.read_bytes() for p in sorted((self.work / "tok").glob("*.npy"))}

    def documents(self, split):
        """The documents in the token files of one split, as text again."""
        eot = self.tok.token_to_id(EOT)
        docs = []
        for name in SHARDS:
            ids = []
            for i in np.load(self.work / "tok" / f"{name}.{split}.npy").tolist():
                if i == eot:
                    docs.append(self.tok.decode(ids))
                    ids = []
                else:
                    ids.append(i)
            self.assertEqual(ids, [], f"{name}.{split}.npy does not end with {EOT}")
        return docs

    def test_duplicates_in_a_later_shard_are_dropped_and_every_document_ends_with_endoftext(self):
        self.assertIn(DEDUP_LINE, self.tokenize(self.tok))
        train, val = self.documents("train"), self.documents("val")     # cut at every <|endoftext|> id
        self.assertEqual(sorted(train + val), sorted(TR + EN + NEW))     # every document once, the two copies gone
        self.assertTrue(train)
        self.assertTrue(val)

    def test_a_second_run_changes_no_file_and_logs_the_same_count(self):
        self.tokenize(self.tok)
        first = self.token_files()
        self.assertEqual(len(first), 6)
        self.assertIn(DEDUP_LINE, self.tokenize(self.tok))
        self.assertEqual(self.token_files(), first)

    def test_a_run_stopped_before_the_last_shard_continues_to_the_same_files(self):
        self.tokenize(self.tok)
        first = self.token_files()
        for split in ("train", "val"):
            (self.work / "tok" / f"en-000-0001.{split}.npy").unlink()
        self.assertIn(DEDUP_LINE, self.tokenize(self.tok))
        self.assertEqual(self.token_files(), first)

    def test_another_tokenizer_is_refused_while_token_files_exist(self):
        self.tokenize(self.tok)
        first = self.token_files()
        old_file = self.tok_path.read_bytes()
        self.tok_path.unlink()
        other = self.train_tokenizer(280)                    # writes another tokenizer to the same path
        self.assertNotEqual(self.tok_path.read_bytes(), old_file)

        with self.assertLogs("data_prep", level="ERROR") as logs:
            with self.assertRaises(SystemExit) as stop:
                data_prep.stage_tokenize(self.work, self.state, other, self.tok_path)
        self.assertEqual(stop.exception.code, 1)
        self.assertIn("another tokenizer", logs.records[0].getMessage())
        self.assertIn("Delete that folder", logs.records[0].getMessage())
        self.assertEqual(self.token_files(), first)

        shutil.rmtree(self.work / "tok")                     # what the message says to do
        self.tokenize(other)
        self.assertNotEqual(self.token_files(), first)

    def test_the_bin_files_are_the_token_files_in_shard_order_and_meta_counts_them(self):
        self.tokenize(self.tok)
        data_prep.stage_bin(self.work, self.state, self.folder, self.tok_path)
        meta = json.loads((self.folder / "meta.json").read_text(encoding="utf-8"))
        for split in ("train", "val"):
            ids = np.fromfile(self.folder / f"{split}.bin", dtype=np.uint16).tolist()
            expected = []
            for name in ("tr-000-0000", "en-000-0000", "en-000-0001"):
                expected += np.load(self.work / "tok" / f"{name}.{split}.npy").tolist()
            self.assertEqual(ids, expected)
            self.assertEqual(meta[f"{split}_tokens"], len(ids))
        self.assertEqual(meta["tokens_by_source"]["tr"] + meta["tokens_by_source"]["en"],
                         meta["train_tokens"] + meta["val_tokens"])

    def test_a_folder_from_before_the_stamp_is_accepted_and_stamped(self):
        stamp = self.work / "tok" / "tokenizer.md5"
        self.assertEqual([m for m in self.tokenize(self.tok) if "no stamp" in m], [])     # a new folder: no remark
        first = self.token_files()
        stamp.unlink()
        self.assertEqual(len([m for m in self.tokenize(self.tok) if "no stamp" in m]), 1)
        self.assertTrue(stamp.exists())
        self.assertEqual(self.token_files(), first)


if __name__ == "__main__":
    unittest.main()

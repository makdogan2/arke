"""Tests for model.py: what forward returns and what generate promises.
A tiny untrained model on the CPU; the whole file runs in a few seconds.

    .venv\\Scripts\\python.exe -m unittest test_model
"""
import math
import unittest
from dataclasses import replace
from unittest import mock
import torch
from model import Arke0, Config

CFG = Config(vocab_size=64, block_size=16, n_embd=32, n_head=2, n_layer=2, dropout=0.0)


def make_model(seed=0):
    torch.manual_seed(seed)
    model = Arke0(CFG)
    model.eval()
    return model


def make_sharp_model():
    """A model with every parameter drawn with std 0.5: matrices, gains and biases. With the initial values
    (gain 1, bias 0, matrices at std 0.02) the two LayerNorms of a block could be swapped without changing a
    number, and attention looks at every position about equally, so a mistake there barely moves the logits."""
    model = make_model()
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.5)
    return model


def prompt(rows, length, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(CFG.vocab_size, (rows, length), generator=g)


def all_logits(model, idx):
    """Logits of every position, (B, T, vocab). forward returns them only together with a loss."""
    with torch.no_grad():
        logits, _ = model(idx, targets=torch.zeros_like(idx))
    return logits


def greedy(model, idx, n):
    """The reference for generate: always take the most likely token, written as plainly as possible."""
    for _ in range(n):
        window = idx[:, -CFG.block_size:]
        nxt = all_logits(model, window)[:, -1, :].argmax(dim=-1, keepdim=True)
        idx = torch.cat((idx, nxt), dim=1)
    return idx


def layer_norm(x, gain, bias):
    """LayerNorm written out: every vector gets mean 0 and variance 1, then its gain and its bias."""
    mean = x.mean(dim=-1, keepdim=True)
    variance = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    return (x - mean) / torch.sqrt(variance + 1e-5) * gain + bias


def plain_logits(sd, idx):
    """The reference for forward: the logits of every position, (B, T, vocab), computed step by step from the
    tensors of a state_dict. It shares no code with model.py, only the names of the weights."""
    T = idx.size(1)
    C = CFG.n_embd
    size = C // CFG.n_head                                         # how many numbers of a vector each head gets
    may_look = torch.tril(torch.ones(T, T, dtype=torch.bool))      # row t is True at the positions 0 .. t
    x = sd["tok_emb.weight"][idx] + sd["pos_emb.weight"][:T]       # token vector + position vector, (B, T, C)
    for layer in range(CFG.n_layer):
        name = f"blocks.{layer}."
        # attention reads the normalized x (pre-norm); what it returns is added to x
        normed = layer_norm(x, sd[name + "ln1.weight"], sd[name + "ln1.bias"])
        qkv = normed @ sd[name + "attn.qkv.weight"].T              # (B, T, 3C): query, key and value side by side
        q, k, v = qkv[:, :, :C], qkv[:, :, C:2 * C], qkv[:, :, 2 * C:]
        heads = []
        for h in range(CFG.n_head):
            part = slice(h * size, (h + 1) * size)                 # this head's part of every vector
            scores = q[:, :, part] @ k[:, :, part].transpose(1, 2) / math.sqrt(size)     # (B, T, T)
            scores = scores.masked_fill(~may_look, -float("inf"))  # a position never looks at later ones
            heads.append(torch.softmax(scores, dim=-1) @ v[:, :, part])
        x = x + torch.cat(heads, dim=-1) @ sd[name + "attn.proj.weight"].T
        # the feed-forward layer in the same way: C -> 4C numbers, GELU, back to C numbers
        normed = layer_norm(x, sd[name + "ln2.weight"], sd[name + "ln2.bias"])
        hidden = normed @ sd[name + "ff.net.0.weight"].T + sd[name + "ff.net.0.bias"]
        hidden = 0.5 * hidden * (1 + torch.erf(hidden / math.sqrt(2)))                   # GELU
        x = x + hidden @ sd[name + "ff.net.2.weight"].T + sd[name + "ff.net.2.bias"]
    x = layer_norm(x, sd["ln_f.weight"], sd["ln_f.bias"])
    return x @ sd["tok_emb.weight"].T                              # weight tying: the output layer is the token table


def sampling_probs(model, idx, **sampling):
    """The probabilities generate draws the first new token from, (B, vocab): what it hands to
    torch.multinomial. The draw itself is replaced by "take the most likely token", so nothing is random."""
    handed = []

    def fake_multinomial(probs, num_samples):
        handed.append(probs.clone())
        return probs.argmax(dim=-1, keepdim=True)

    with mock.patch("torch.multinomial", fake_multinomial):
        model.generate(idx, 1, **sampling)
    return handed[0]


class TestForward(unittest.TestCase):
    def setUp(self):
        self.model = make_model()
        self.idx = prompt(3, 10)

    def test_with_targets_scores_every_position(self):
        targets = prompt(3, 10, seed=2)       # not the inputs: with the tied head a token scores itself highest
        logits, loss = self.model(self.idx, targets=targets)
        self.assertEqual(logits.shape, (3, 10, CFG.vocab_size))
        self.assertEqual(loss.shape, ())
        # an untrained model knows nothing: its loss is close to a uniform guess over the vocabulary
        self.assertAlmostEqual(loss.item(), math.log(CFG.vocab_size), delta=0.05)

    def test_without_targets_returns_the_last_position_only(self):
        with torch.no_grad():
            logits, loss = self.model(self.idx)
        self.assertIsNone(loss)
        self.assertEqual(logits.shape, (3, 1, CFG.vocab_size))
        self.assertTrue(torch.allclose(logits, all_logits(self.model, self.idx)[:, -1:, :], atol=1e-5))

    def test_head_shares_the_embedding_matrix(self):
        self.assertIs(self.model.head.weight, self.model.tok_emb.weight)

    def test_a_position_cannot_see_later_tokens(self):
        changed = self.idx.clone()
        changed[:, 6] = (changed[:, 6] + 1) % CFG.vocab_size
        before, after = all_logits(self.model, self.idx), all_logits(self.model, changed)
        self.assertTrue(torch.equal(before[:, :6], after[:, :6]))       # positions 0-5 never saw token 6
        self.assertFalse(torch.allclose(before[:, 6:], after[:, 6:]))   # position 6 and later did

    def test_logits_match_the_computation_written_out(self):
        # The other tests compare model.py with itself (forward with forward_cached, generate with a loop
        # around forward): a change made to all of its paths at once passes them, but not this one.
        model = make_sharp_model()
        idx = prompt(2, 12)
        diff = (all_logits(model, idx) - plain_logits(model.state_dict(), idx)).abs().max().item()
        self.assertLess(diff, 1e-4)

    def test_loss_is_the_mean_of_minus_log_probability_of_each_target(self):
        model = make_sharp_model()            # a wrong pairing moves its loss more than an untrained model's
        targets = prompt(3, 10, seed=2)
        with torch.no_grad():
            logits, loss = model(self.idx, targets=targets)
        total = 0.0
        for row in range(3):
            for t in range(10):
                log_probs = torch.log_softmax(logits[row, t], dim=-1)     # (vocab,): what position t predicts
                total += -log_probs[targets[row, t]].item()               # the entry of its own target
        self.assertAlmostEqual(loss.item(), total / 30, places=4)

    def test_state_dict_holds_exactly_these_names(self):
        # Checkpoints are loaded by these names, and arke_np.py looks the weights up by them. A renamed layer
        # or one more entry (the "causal" table, if it lost persistent=False) would stop every checkpoint
        # written so far from loading. Change this list only together with a deliberate change of the model.
        in_a_block = ["ln1.weight", "ln1.bias", "attn.qkv.weight", "attn.proj.weight", "ln2.weight", "ln2.bias",
                      "ff.net.0.weight", "ff.net.0.bias", "ff.net.2.weight", "ff.net.2.bias"]
        want = {"tok_emb.weight", "pos_emb.weight", "ln_f.weight", "ln_f.bias", "head.weight"}
        for layer in range(CFG.n_layer):
            for name in in_a_block:
                want.add(f"blocks.{layer}.{name}")
        self.assertEqual(set(self.model.state_dict()), want)


class TestGenerate(unittest.TestCase):
    def setUp(self):
        self.model = make_model()
        self.idx = prompt(3, 5)

    def test_keeps_the_prompt_and_appends_tokens(self):
        torch.manual_seed(0)
        out = self.model.generate(self.idx, 7)
        self.assertEqual(out.shape, (3, 12))
        self.assertTrue(torch.equal(out[:, :5], self.idx))
        self.assertTrue(((out >= 0) & (out < CFG.vocab_size)).all())

    def test_same_seed_gives_the_same_tokens(self):
        torch.manual_seed(7)
        first = self.model.generate(self.idx, 10, temperature=0.8, top_k=20)
        torch.manual_seed(7)
        second = self.model.generate(self.idx, 10, temperature=0.8, top_k=20)
        self.assertTrue(torch.equal(first, second))

    def test_a_model_in_train_mode_is_refused(self):
        self.model.train()                    # the mode a model is in until eval() is called
        with self.assertRaises(AssertionError) as caught:
            self.model.generate(self.idx, 1)
        self.assertIn("model.eval()", str(caught.exception))

    def test_top_k_above_the_vocabulary_keeps_every_token(self):
        torch.manual_seed(7)
        everything = self.model.generate(self.idx, 10)
        torch.manual_seed(7)
        out = self.model.generate(self.idx, 10, top_k=CFG.vocab_size + 1)
        self.assertTrue(torch.equal(out, everything))
        # the same tokens could be luck; the probabilities they were drawn from are equal too
        self.assertTrue(torch.equal(sampling_probs(self.model, self.idx, top_k=CFG.vocab_size + 1),
                                    sampling_probs(self.model, self.idx)))

    def test_top_k_1_is_greedy(self):
        out = self.model.generate(self.idx, 8, top_k=1)
        self.assertTrue(torch.equal(out, greedy(self.model, self.idx, 8)))

    def test_tiny_top_p_is_greedy(self):
        # the most likely token always stays, whatever top_p is
        out = self.model.generate(self.idx, 8, top_p=1e-6)
        self.assertTrue(torch.equal(out, greedy(self.model, self.idx, 8)))

    def test_very_low_temperature_is_greedy(self):
        out = self.model.generate(self.idx, 8, temperature=1e-4)
        self.assertTrue(torch.equal(out, greedy(self.model, self.idx, 8)))

    def test_generates_past_the_block_size(self):
        # 5 + 20 tokens do not fit in block_size 16: the window slides and generating goes on
        out = self.model.generate(self.idx, 20, top_k=1)
        self.assertEqual(out.shape, (3, 25))
        self.assertTrue(torch.equal(out, greedy(self.model, self.idx, 20)))

    def test_stop_token_finishes_a_row(self):
        first = greedy(self.model, self.idx, 1)[:, -1]          # what each row writes first
        stop = first[0].item()
        out = self.model.generate(self.idx, 6, top_k=1, stop_token=stop)
        self.assertTrue((out[0, 5:] == stop).all())             # row 0 stopped at once: only stop tokens after it
        for row in range(1, 3):
            if first[row].item() != stop:                       # a row that wrote something else kept going
                self.assertEqual(out[row, 5].item(), first[row].item())

    def test_a_finished_row_writes_only_the_stop_token(self):
        # A huge repetition penalty makes the model avoid every token it has already written, the stop
        # token included: left to itself a row would write something else right after stopping.
        sampling = dict(top_k=1, repetition_penalty=1e3)
        stop = self.model.generate(self.idx[:1], 1, **sampling)[0, -1].item()   # what row 0 writes first
        other = self.idx[:1].clone()
        other[0, 0] = stop                        # row 1 has that token in its prompt, so it will not write it
        both = torch.cat((self.idx[:1], other))
        free = self.model.generate(both, 6, **sampling)
        self.assertEqual(free[0, 5].item(), stop)
        self.assertNotEqual(free[0, 6].item(), stop)            # without a stop token row 0 moves on
        self.assertFalse((free[1, 5:] == stop).any())
        out = self.model.generate(both, 6, stop_token=stop, **sampling)
        self.assertEqual(out.shape, (2, 11))                    # row 1 keeps the loop going to the end
        self.assertTrue((out[0, 5:] == stop).all())             # row 0 finished: only the stop token after that
        self.assertTrue(torch.equal(out[1], free[1]))           # and row 1 writes what it would have written

    def test_generating_ends_early_when_every_row_has_stopped(self):
        same = self.idx[:1].repeat(3, 1)                        # three copies of one prompt write the same token
        stop = greedy(self.model, same, 1)[0, -1].item()
        out = self.model.generate(same, 6, top_k=1, stop_token=stop)
        self.assertEqual(out.shape, (3, 6))                     # 5 prompt tokens + the stop token, not 5 + 6

    def test_repetition_penalty_of_one_changes_nothing(self):
        plain = self.model.generate(self.idx, 8, top_k=1)
        self.assertTrue(torch.equal(self.model.generate(self.idx, 8, top_k=1, repetition_penalty=1.0), plain))

    def test_repetition_penalty_lowers_the_tokens_already_in_the_context(self):
        penalty = 3.0
        scores = all_logits(self.model, self.idx)[:, -1, :].clone()
        for row in range(3):
            for token in set(self.idx[row].tolist()):           # each seen token is penalized once
                s = scores[row, token]
                scores[row, token] = s / penalty if s > 0 else s * penalty
        out = self.model.generate(self.idx, 1, top_k=1, repetition_penalty=penalty)
        self.assertTrue(torch.equal(out[:, -1], scores.argmax(dim=-1)))


class TestSamplingRules(unittest.TestCase):
    """What temperature, top_k, top_p and the repetition penalty do to scores chosen by hand, at settings
    that are not greedy: the exact probabilities the next token is drawn from. forward is replaced and
    gives every row the same four scores, as if the vocabulary had four tokens."""

    def setUp(self):
        self.model = make_model()
        # The tokens 0, 1, 2, 3 get the probabilities 0.15, 0.5, 0.05, 0.3. They are not in order, so a
        # rule that keeps the first tokens instead of the most likely ones gives other numbers.
        self.fix_scores([math.log(0.15), math.log(0.5), math.log(0.05), math.log(0.3)])

    def fix_scores(self, scores):
        fixed = torch.tensor(scores)
        self.model.forward = lambda idx, targets=None: (fixed.repeat(idx.size(0), 1, 1), None)

    def probs(self, seen=(0,), **sampling):
        """The four probabilities for one row whose prompt is the tokens in `seen`."""
        return sampling_probs(self.model, torch.tensor([list(seen)]), **sampling)[0].tolist()

    def assert_probs(self, got, want):
        self.assertEqual(len(got), len(want))
        for g, w in zip(got, want):
            self.assertAlmostEqual(g, w, places=5)

    def test_without_options_the_probabilities_are_the_softmax_of_the_scores(self):
        self.assert_probs(self.probs(), [0.15, 0.5, 0.05, 0.3])

    def test_temperature_divides_the_scores(self):
        # dividing a logarithm by 0.5 squares the probability: 0.0225, 0.25, 0.0025, 0.09, together 0.365
        self.assert_probs(self.probs(temperature=0.5), [0.0225 / 0.365, 0.25 / 0.365, 0.0025 / 0.365, 0.09 / 0.365])

    def test_top_k_keeps_the_k_most_likely_tokens(self):
        # tokens 1 and 3 stay and share everything: 0.5 / 0.8 and 0.3 / 0.8
        self.assert_probs(self.probs(top_k=2), [0.0, 0.625, 0.0, 0.375])

    def test_top_p_keeps_the_token_that_crosses_the_threshold(self):
        # 0.5 alone is below 0.75; the next token brings the sum to 0.8, so it is needed and stays
        self.assert_probs(self.probs(top_p=0.75), [0.0, 0.625, 0.0, 0.375])
        # 0.9 needs three tokens (0.5 + 0.3 + 0.15 = 0.95): only the least likely one is cut
        self.assert_probs(self.probs(top_p=0.9), [0.15 / 0.95, 0.5 / 0.95, 0.0, 0.3 / 0.95])

    def test_top_p_counts_the_probabilities_after_temperature(self):
        # at temperature 0.5 the two most likely tokens already hold (0.25 + 0.09) / 0.365 = 0.93 of the total
        self.assert_probs(self.probs(temperature=0.5, top_p=0.9), [0.0, 0.25 / 0.34, 0.0, 0.09 / 0.34])

    def test_top_p_counts_the_probabilities_after_top_k(self):
        # top_k=3 cuts the 0.05 token first; of the 0.95 that is left the two most likely tokens hold
        # 0.8 / 0.95 = 0.84, enough for 0.82. Counted before that cut they hold 0.8 and a third token would stay.
        self.assert_probs(self.probs(top_k=3, top_p=0.82), [0.0, 0.625, 0.0, 0.375])

    def test_repetition_penalty_lowers_a_seen_token_whatever_the_sign_of_its_score(self):
        self.fix_scores([2.0, 1.0, -1.0, 0.0])
        # Tokens 1 and 2 are in the prompt (token 1 twice: it is still penalized once). With penalty 2 the
        # positive score 1.0 is divided (0.5) and the negative score -1.0 is multiplied (-2.0).
        weights = [math.exp(2.0), math.exp(0.5), math.exp(-2.0), math.exp(0.0)]
        self.assert_probs(self.probs(seen=(1, 2, 1), repetition_penalty=2.0), [w / sum(weights) for w in weights])

    def test_repetition_penalty_looks_only_at_the_context_window(self):
        self.fix_scores([2.0, 1.0, -1.0, 0.0])
        # One token more than block_size: token 1 at the start has left the window and keeps its score 1.0.
        # Token 2 fills the window and is penalized (-2.0).
        weights = [math.exp(2.0), math.exp(1.0), math.exp(-2.0), math.exp(0.0)]
        self.assert_probs(self.probs(seen=[1] + [2] * CFG.block_size, repetition_penalty=2.0),
                          [w / sum(weights) for w in weights])


class TestKVCache(unittest.TestCase):
    """generate(kv_cache=True) must write what generate writes: the cache only saves work."""

    def setUp(self):
        self.model = make_model()
        # A second model for comparing texts. With the default initial weights the greedy text of a tiny
        # model is nearly "repeat the last token" whatever the context says, so a wrong cache could still
        # write the same text. Bigger weights make the next token depend on the whole context, and
        # dropout above 0 shows a cached path that leaves dropout on in eval mode.
        torch.manual_seed(0)
        self.sharp = Arke0(replace(CFG, dropout=0.1))
        with torch.no_grad():
            for p in self.sharp.parameters():
                if p.dim() >= 2:                     # every weight matrix, the embeddings included
                    p.normal_(0, 0.3)
        self.sharp.eval()

    def assert_same_text(self, idx, n, **sampling):
        torch.manual_seed(3)
        plain = self.sharp.generate(idx, n, **sampling)
        torch.manual_seed(3)
        cached = self.sharp.generate(idx, n, kv_cache=True, **sampling)
        self.assertTrue(torch.equal(cached, plain))

    def test_logits_match_the_full_forward_one_token_at_a_time(self):
        idx = prompt(3, CFG.block_size)
        full = all_logits(self.model, idx)
        caches = [{} for _ in self.model.blocks]
        with torch.no_grad():
            for p in range(CFG.block_size):
                step = self.model.forward_cached(idx[:, p:p + 1], caches, p)
                self.assertEqual(step.shape, (3, 1, CFG.vocab_size))
                self.assertTrue(torch.allclose(step[:, 0], full[:, p], atol=1e-5), f"position {p}")

    def test_a_prompt_enters_the_cache_in_one_call(self):
        idx = prompt(3, 9)
        full = all_logits(self.model, idx)
        caches = [{} for _ in self.model.blocks]
        with torch.no_grad():
            first = self.model.forward_cached(idx[:, :6], caches, 0)          # six tokens together
            self.assertTrue(torch.allclose(first[:, 0], full[:, 5], atol=1e-5))
            for p in range(6, 9):                                             # then one at a time
                step = self.model.forward_cached(idx[:, p:p + 1], caches, p)
                self.assertTrue(torch.allclose(step[:, 0], full[:, p], atol=1e-5), f"position {p}")

    def test_several_tokens_can_follow_tokens_already_in_the_cache(self):
        idx = prompt(3, 9)
        full = all_logits(self.model, idx)
        caches = [{} for _ in self.model.blocks]
        with torch.no_grad():
            self.model.forward_cached(idx[:, :4], caches, 0)
            later = self.model.forward_cached(idx[:, 4:7], caches, 4)         # three more, starting at position 4
            self.assertTrue(torch.allclose(later[:, 0], full[:, 6], atol=1e-5))
            last = self.model.forward_cached(idx[:, 7:9], caches, 7)
            self.assertTrue(torch.allclose(last[:, 0], full[:, 8], atol=1e-5))

    def test_greedy_text_is_the_same(self):
        for length in (1, 5):
            self.assert_same_text(prompt(3, length), 10, top_k=1)

    def test_sampled_text_is_the_same(self):
        self.assert_same_text(prompt(3, 5), 10, temperature=0.8, top_k=20)
        self.assert_same_text(prompt(3, 5), 10, top_p=0.9)

    def test_same_text_up_to_the_last_row_of_the_table(self):
        self.assert_same_text(prompt(2, 4), 12, top_k=1)        # 4 + 12 = block_size: the table is full at the end

    def test_same_text_when_the_window_slides(self):
        self.assert_same_text(prompt(3, 5), 20, top_k=1)        # 5 + 20 > block_size: the cache is dropped on the way

    def test_same_text_for_a_prompt_longer_than_block_size(self):
        self.assert_same_text(prompt(2, 20), 5, top_k=1)        # never fits: the plain path from the first step

    def test_the_cache_is_used_until_the_window_slides(self):
        calls = []                                   # one entry per plain forward; the cached path never calls it
        plain_forward = self.model.forward
        self.model.forward = lambda *args, **kwargs: calls.append(1) or plain_forward(*args, **kwargs)
        self.model.generate(prompt(2, 4), 13, top_k=1, kv_cache=True)     # the last step sees 16 tokens: it still fits
        self.assertEqual(len(calls), 0)
        self.model.generate(prompt(2, 4), 15, top_k=1, kv_cache=True)     # two more steps, on 17 and 18 tokens
        self.assertEqual(len(calls), 2)

    def test_same_text_with_stop_token_and_repetition_penalty(self):
        idx = prompt(3, 5)
        stop = greedy(self.sharp, idx, 1)[0, -1].item()
        self.assert_same_text(idx, 8, top_k=1, stop_token=stop)
        self.assert_same_text(idx, 8, top_k=1, repetition_penalty=1.3)


if __name__ == "__main__":
    unittest.main()

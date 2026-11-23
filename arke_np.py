"""Arke's forward pass in plain NumPy: no PyTorch, every operation written out.
One sequence at a time: x is (T, C), T positions with C numbers each."""
import math
import numpy as np

erf = np.vectorize(math.erf, otypes=[np.float32])   # math.erf takes one number; this applies it to every element


def linear(x, weight, bias=None):
    """A Linear layer. PyTorch stores its weight as (out, in), so the product needs the transpose."""
    y = x @ weight.T
    return y if bias is None else y + bias


def layernorm(x, gain, bias, eps=1e-5):
    """Shift and scale every position's vector to mean 0 and variance 1, then apply the learned gain and bias."""
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gain + bias


def gelu(x):
    """The exact GELU (with erf), as nn.GELU() computes it."""
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def softmax(x):
    """Turn scores into probabilities along the last axis. Subtracting the maximum first keeps exp from overflowing."""
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def attention(x, w, p, n_head):
    """Causal multi-head attention for a whole sequence.
    w: dict of weights by name; p: the layer's name prefix, e.g. "blocks.0.attn."."""
    T, C = x.shape
    hs = C // n_head                                      # head size
    q, k, v = np.split(linear(x, w[p + "qkv.weight"]), 3, axis=-1)
    # (T, C) -> (heads, T, head size): every head gets its own slice of each vector
    q = q.reshape(T, n_head, hs).transpose(1, 0, 2)
    k = k.reshape(T, n_head, hs).transpose(1, 0, 2)
    v = v.reshape(T, n_head, hs).transpose(1, 0, 2)
    scores = q @ k.transpose(0, 2, 1) / math.sqrt(hs)     # (heads, T, T): row i = how well position i's query matches every key
    future = np.triu(np.ones((T, T), dtype=bool), k=1)    # True above the diagonal: column j > row i
    scores = np.where(future, -np.inf, scores)            # a position may not look ahead
    y = softmax(scores) @ v                               # (heads, T, head size): weighted sums of the values
    y = y.transpose(1, 0, 2).reshape(T, C)                # put the heads back side by side
    return linear(y, w[p + "proj.weight"])


def block(x, w, p, n_head):
    """One transformer block. p is its name prefix, e.g. "blocks.0."."""
    x = x + attention(layernorm(x, w[p + "ln1.weight"], w[p + "ln1.bias"]), w, p + "attn.", n_head)
    h = layernorm(x, w[p + "ln2.weight"], w[p + "ln2.bias"])
    h = gelu(linear(h, w[p + "ff.net.0.weight"], w[p + "ff.net.0.bias"]))     # C -> 4C numbers, then GELU
    return x + linear(h, w[p + "ff.net.2.weight"], w[p + "ff.net.2.bias"])    # back to C numbers


def forward(idx, w, n_layer, n_head):
    """Token ids (T,) -> logits (T, vocab): for every position, a score for each possible next token."""
    T = len(idx)
    x = w["tok_emb.weight"][idx] + w["pos_emb.weight"][:T]    # row idx[i] of the token table + row i of the position table
    for i in range(n_layer):
        x = block(x, w, f"blocks.{i}.", n_head)
    x = layernorm(x, w["ln_f.weight"], w["ln_f.bias"])
    return linear(x, w["tok_emb.weight"])                     # weight tying: the output layer is the token table
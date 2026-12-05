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


# --- KV cache: generating one token at a time ---
# A position's key and value depend only on that position and the ones before it, so they never change
# once computed. The cache keeps them; each step computes only the newest token's.


def new_cache(n_layer, n_head, block_size, head_size):
    """Empty key and value tables: (layers, heads, block_size, head size) each, filled in as tokens arrive."""
    K = np.zeros((n_layer, n_head, block_size, head_size), dtype=np.float32)
    V = np.zeros((n_layer, n_head, block_size, head_size), dtype=np.float32)
    return K, V


def attention_step(x, w, p, n_head, K, V, pos):
    """attention for one new token at position pos. x is (1, C).
    K, V: this layer's tables (heads, block_size, head size); rows 0 .. pos-1 are already filled."""
    C = x.shape[1]
    hs = C // n_head
    q, k, v = np.split(linear(x, w[p + "qkv.weight"]), 3, axis=-1)
    q = q.reshape(1, n_head, hs).transpose(1, 0, 2)       # (heads, 1, head size)
    K[:, pos] = k.reshape(n_head, hs)                     # store the new key and value in row pos
    V[:, pos] = v.reshape(n_head, hs)
    keys = K[:, :pos + 1]                                 # (heads, pos+1, head size): every key up to and including pos
    values = V[:, :pos + 1]
    scores = q @ keys.transpose(0, 2, 1) / math.sqrt(hs)  # (heads, 1, pos+1): no mask, the table holds no future
    y = softmax(scores) @ values                          # (heads, 1, head size)
    y = y.transpose(1, 0, 2).reshape(1, C)
    return linear(y, w[p + "proj.weight"])


def block_step(x, w, p, n_head, K, V, pos):
    """block for one new token. Only attention needs the cache: LayerNorm and the feed-forward layer
    work on each position by itself."""
    x = x + attention_step(layernorm(x, w[p + "ln1.weight"], w[p + "ln1.bias"]), w, p + "attn.", n_head, K, V, pos)
    h = layernorm(x, w[p + "ln2.weight"], w[p + "ln2.bias"])
    h = gelu(linear(h, w[p + "ff.net.0.weight"], w[p + "ff.net.0.bias"]))
    return x + linear(h, w[p + "ff.net.2.weight"], w[p + "ff.net.2.bias"])


def forward_step(token, pos, w, n_layer, n_head, K, V):
    """One token id at position pos -> logits (vocab,) for the next token. K, V from new_cache;
    positions 0 .. pos-1 must have gone through forward_step before, in order."""
    x = w["tok_emb.weight"][token:token + 1] + w["pos_emb.weight"][pos:pos + 1]    # (1, C)
    for i in range(n_layer):
        x = block_step(x, w, f"blocks.{i}.", n_head, K[i], V[i], pos)            # K[i]: layer i's table, a view
    x = layernorm(x, w["ln_f.weight"], w["ln_f.bias"])
    return linear(x, w["tok_emb.weight"])[0]


# --- Generating text: sample a token, feed it back, repeat ---


def sample(logits, temperature, top_k, rng):
    """Pick the next token id from one position's logits (vocab,): divide by temperature, keep only
    the top_k highest scores (None keeps all), then draw from the softmax."""
    logits = logits.astype(np.float64) / temperature      # float64: rng.choice wants probabilities that add up to 1 closely
    if top_k is not None:
        kth = np.sort(logits)[-top_k]                     # the k-th highest score
        logits = np.where(logits < kth, -np.inf, logits)  # every lower one gets probability 0
    return int(rng.choice(len(logits), p=softmax(logits)))


def generate(prompt, n_new, w, n_layer, n_head, block_size, temperature=1.0, top_k=None, seed=0):
    """Prompt token ids -> the prompt followed by n_new sampled ids, with the KV cache.
    The cache has block_size rows and there is no sliding window, so prompt + n_new must fit in it."""
    assert len(prompt) + n_new <= block_size, "prompt + n_new must fit in block_size"
    rng = np.random.default_rng(seed)
    K, V = new_cache(n_layer, n_head, block_size, w["tok_emb.weight"].shape[1] // n_head)
    ids = list(prompt)
    for pos in range(len(prompt) + n_new - 1):            # the last sampled token is never fed back: nothing follows it
        logits = forward_step(ids[pos], pos, w, n_layer, n_head, K, V)
        if pos >= len(prompt) - 1:                        # from the prompt's last token on, every step adds a new token
            ids.append(sample(logits, temperature, top_k, rng))
    return ids

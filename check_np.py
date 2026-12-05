"""Compare arke_np.py with PyTorch on random numbers: prints the largest difference per function
and exits with an error if one of them is above its limit."""
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

import arke_np as A
from model import Arke0, Config, MultiHeadAttention


failed = []                        # names of the rows that came out wrong


def report(name, mine, ref, tol=1e-5):
    """Print the largest difference between mine and ref; a difference above tol is a failure."""
    diff = np.abs(mine - ref.numpy()).max()
    ok = diff <= tol               # this way round a NaN difference fails too: NaN <= tol is False
    print(f"{name:10s} max diff {diff:.2e}" + ("" if ok else f"   <-- above {tol:g}"))
    if not ok:
        failed.append(name)


torch.manual_seed(0)
x = torch.randn(5, 16)             # 5 positions, 16 numbers each
lin = nn.Linear(16, 8)
ln = nn.LayerNorm(16)

with torch.no_grad():
    ln.weight.normal_()            # a new LayerNorm has gain 1 and bias 0: random values test them too
    ln.bias.normal_()
    report("linear", A.linear(x.numpy(), lin.weight.numpy(), lin.bias.numpy()), lin(x))
    report("layernorm", A.layernorm(x.numpy(), ln.weight.numpy(), ln.bias.numpy()), ln(x))
    report("gelu", A.gelu(x.numpy()), F.gelu(x))
    report("softmax", A.softmax(x.numpy()), F.softmax(x, dim=-1))

    cfg = Config(n_embd=32, n_head=4, block_size=16, dropout=0.0)
    attn = MultiHeadAttention(cfg).eval()
    w = {"attn." + name: t.numpy() for name, t in attn.state_dict().items()}
    xa = torch.randn(10, 32)       # 10 positions, 32 numbers each
    report("attention", A.attention(xa.numpy(), w, "attn.", cfg.n_head), attn(xa[None])[0])

    cfg = Config(vocab_size=100, block_size=16, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
    model = Arke0(cfg).eval()
    for name, t in model.named_parameters():
        if t.dim() == 1:           # gains and biases start at 1 and 0: random values test them too
            t.normal_()
        if "qkv" in name:          # at the initial std 0.02 every attention is almost uniform: sharper weights test the keys
            t.normal_()
    w = {name: t.numpy() for name, t in model.state_dict().items()}
    idx = torch.randint(cfg.vocab_size, (1, cfg.block_size))    # one row of 16 random token ids
    logits, _ = model(idx, idx)    # with targets the model returns the logits of every position
    report("forward", A.forward(idx[0].numpy(), w, cfg.n_layer, cfg.n_head), logits[0])

    # KV cache: the same 16 tokens one at a time must give the same logits as forward on all of them
    K, V = A.new_cache(cfg.n_layer, cfg.n_head, cfg.block_size, cfg.n_embd // cfg.n_head)
    steps = np.stack([A.forward_step(int(t), pos, w, cfg.n_layer, cfg.n_head, K, V) for pos, t in enumerate(idx[0])])
    report("cache/np", steps, torch.from_numpy(A.forward(idx[0].numpy(), w, cfg.n_layer, cfg.n_head)))
    report("cache/pt", steps, logits[0])

    # sample: the frequency of each token over many draws must match the probabilities PyTorch's generate uses
    z = torch.randn(cfg.vocab_size)
    pt = z / 0.8
    pt[pt < torch.topk(pt, 5).values[-1]] = -float("inf")
    rng = np.random.default_rng(0)
    draws = [A.sample(z.numpy(), 0.8, 5, rng) for _ in range(100_000)]
    freq = np.bincount(draws, minlength=cfg.vocab_size) / len(draws)
    report("sample", freq, F.softmax(pt, dim=-1), tol=1e-2)   # 100,000 draws: sampling noise is about 3e-3

    # generate: with top_k=1 there is no randomness (always the highest score), so the tokens must equal PyTorch's
    prompt = idx[0, :4]
    mine = A.generate(prompt.tolist(), 12, w, cfg.n_layer, cfg.n_head, cfg.block_size, top_k=1)
    ref = model.generate(prompt[None], 12, top_k=1)[0].tolist()
    same = mine == ref
    print("generate   same tokens as PyTorch:", same)
    if not same:
        failed.append("generate")

if failed:
    sys.exit("FAILED: " + ", ".join(failed))   # prints the message and ends with exit code 1
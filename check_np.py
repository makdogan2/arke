"""Compare arke_np.py with PyTorch on random numbers: prints the largest difference per function."""
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

import arke_np as A
from model import Arke0, Config, MultiHeadAttention


def report(name, mine, ref):
    print(f"{name:10s} max diff {np.abs(mine - ref.numpy()).max():.2e}")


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
    w = {name: t.numpy() for name, t in model.state_dict().items()}
    idx = torch.randint(cfg.vocab_size, (1, cfg.block_size))    # one row of 16 random token ids
    logits, _ = model(idx, idx)    # with targets the model returns the logits of every position
    report("forward", A.forward(idx[0].numpy(), w, cfg.n_layer, cfg.n_head), logits[0])
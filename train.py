import argparse, importlib.util, json, math, os, signal, sys, time
from datetime import datetime, timedelta
import numpy as np
import torch
from pathlib import Path
from dataclasses import asdict
from tokenizers import Tokenizer
from model import Config, Arke0

ROOT = Path(__file__).parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Turkish text also when the output goes to a file

def clock_time(text):
    """--until's value: "08:00" -> (8, 0). Raising this error makes argparse refuse the argument in one line."""
    parts = text.split(":")
    if len(parts) != 2 or not all(p.isdigit() for p in parts) or int(parts[0]) > 23 or int(parts[1]) > 59:
        raise argparse.ArgumentTypeError(f"{text!r} is not a clock time like 08:00")
    return int(parts[0]), int(parts[1])

# model size from the command line; defaults come from Config, so plain `train.py` is unchanged
parser = argparse.ArgumentParser()
parser.add_argument("--n_layer", type=int, default=Config.n_layer)
parser.add_argument("--n_embd",  type=int, default=Config.n_embd)
parser.add_argument("--n_head",  type=int, default=Config.n_head)
parser.add_argument("--dropout", type=float, default=Config.dropout,
                    help="dropout rate; 0 for pretraining on plenty of data (measured in DEFTER.md)")
parser.add_argument("--block_size", type=int, default=Config.block_size,
                    help="context length in tokens (the position table has this many rows)")
parser.add_argument("--batch_size", type=int, default=64,
                    help="windows per training step; keep batch_size x block_size fixed to keep the token budget")
parser.add_argument("--seq-warmup", type=int, default=0,
                    help="sequence length warmup: for this many steps train on windows of half the block size, "
                         "twice as many per step (same tokens), then on full windows; 0 turns it off")
parser.add_argument("--name", default="arke0_bpe",
                    help="<name>.pt is the best model, <name>_last.pt the latest state, runs/<name>.json the log")
parser.add_argument("--data", default="data",
                    help="folder with train.bin, val.bin and meta.json from data_prep.py")
parser.add_argument("--resume", action="store_true",
                    help="continue from <name>_last.pt (model size, data and schedule come from the checkpoint)")
parser.add_argument("--overwrite", action="store_true",
                    help="start a new run although <name>.pt or <name>_last.pt is on disk; they are replaced")
parser.add_argument("--seed", type=int, default=1337,
                    help="sets the initial weights and the training batches; --resume takes both from the checkpoint")
parser.add_argument("--max-iters", type=int, default=8000)
parser.add_argument("--eval-every", type=int, default=500)
parser.add_argument("--save-every", type=int, default=500)
parser.add_argument("--deterministic", action="store_true",
                    help="use only deterministic GPU kernels: the same seed gives bit-identical weights "
                         "(--resume keeps the checkpoint's setting)")
parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                    help="torch.compile the model (needs Triton; on Windows: uv pip install triton-windows)")
parser.add_argument("--stop-at", type=int, default=None,
                    help="quit at this step without finishing (simulates a crash, for testing --resume)")
parser.add_argument("--hours", type=float, default=None,
                    help="stop this session after this many hours: save, exit, continue later with --resume")
parser.add_argument("--until", type=clock_time, default=None,
                    help="stop this session at this clock time, e.g. 08:00 (tomorrow if it has passed today)")
args = parser.parse_args()
# Numbers that cannot work are refused here, in one line, before a checkpoint, the data or the model is
# loaded: later they fail as a traceback (a division by zero in the loop, a tensor of the wrong shape).
for flag, value, least in (("--n_layer", args.n_layer, 1), ("--n_embd", args.n_embd, 1), ("--n_head", args.n_head, 1),
                           ("--block_size", args.block_size, 1), ("--batch_size", args.batch_size, 1),
                           ("--eval-every", args.eval_every, 1), ("--save-every", args.save_every, 1),
                           ("--max-iters", args.max_iters, 0), ("--seq-warmup", args.seq_warmup, 0)):
    if value < least:
        parser.error(f"{flag} must be at least {least}, not {value}")
if args.n_embd % args.n_head:
    parser.error(f"--n_embd ({args.n_embd}) must be a multiple of --n_head ({args.n_head}): "
                 "every head gets the same share of each vector")
if not 0 <= args.dropout < 1:
    parser.error(f"--dropout is the share of numbers set to zero: at least 0 and below 1, not {args.dropout}")
if args.hours is not None and args.hours < 0:
    parser.error(f"--hours must be at least 0, not {args.hours}")

batch_size = args.batch_size
max_iters  = args.max_iters
warmup     = 200
eval_every = args.eval_every
save_every = args.save_every
max_lr     = 6e-4
min_lr     = 6e-5

ckpt_best = ROOT / f"{args.name}.pt"
ckpt_last = ROOT / f"{args.name}_last.pt"
run_log   = ROOT / "runs" / f"{args.name}.json"
# A new run writes <name>.pt at step 0 and <name>_last.pt at its first save. Under a name that is already
# on disk (a forgotten --resume) that would replace a trained model with an untrained one, so stop here.
# The run log counts too: it is what the plots read, and it can outlive checkpoints that were deleted.
on_disk = [p.relative_to(ROOT).as_posix() for p in (ckpt_best, ckpt_last, run_log) if p.exists()]
if args.resume and args.overwrite:
    parser.error("--resume continues the run and --overwrite replaces it: pass only one of them")
if on_disk and not args.resume and not args.overwrite:
    parser.error(f"the name {args.name} is taken ({', '.join(on_disk)} on disk) and a new run would replace it: "
                 "continue it with --resume, pick another --name, or pass --overwrite to start over")
if args.resume and not ckpt_last.exists():
    parser.error(f"--resume continues from {ckpt_last.name}, and that file is not on disk")
# load to CPU: RNG states must stay CPU tensors; weights and optimizer state
# are copied to the GPU by load_state_dict
ckpt = torch.load(ckpt_last, map_location="cpu", weights_only=True) if args.resume else None
# The file written at the end of a run holds the eval of its last step. Continuing from it would only
# evaluate that step a second time (a doubled row in the history) and write the same files again.
if ckpt and ckpt["step"] == ckpt["train"]["max_iters"] and ckpt["history"] and ckpt["history"][-1]["step"] == ckpt["step"]:
    parser.error(f"{ckpt_last.name} is a finished run (step {ckpt['step']} of {ckpt['train']['max_iters']}): "
                 "nothing to continue")

# what --resume reads from the checkpoint; the same arguments on the command line are then not used
FROM_CHECKPOINT = ("--n_layer", "--n_embd", "--n_head", "--dropout", "--block_size", "--batch_size", "--seq-warmup",
                   "--data", "--seed", "--max-iters", "--eval-every", "--save-every", "--deterministic")

def rel(path, base):
    """Path as stored in checkpoints: relative, so the repo can move."""
    return Path(os.path.relpath(path, base)).as_posix()

# token ids as uint16 on disk; memmap reads only the windows we sample, the file never has to fit in RAM
data_dir = ROOT / (ckpt["data"] if ckpt else args.data)
if not (data_dir / "meta.json").exists():
    parser.error(f"{rel(data_dir, ROOT)}/meta.json is not on disk: the data folder "
                 f"({'the one in the checkpoint' if ckpt else '--data'}) must be one that data_prep.py wrote")
meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
val_data   = np.memmap(data_dir / "val.bin",   dtype=np.uint16, mode="r")
# per-language validation sets from data_prep.py: val_tr.bin, val_en.bin and their characters per token
val_sources = meta.get("val_sources", {})
eval_sets = {"train": train_data, "val": val_data}
for src in val_sources:
    eval_sets[f"val_{src}"] = np.memmap(data_dir / f"val_{src}.bin", dtype=np.uint16, mode="r")
tok_file = data_dir / meta["tokenizer"]
tok = Tokenizer.from_file(str(tok_file))

# Some GPU kernels add numbers in whatever order their threads finish (atomic adds), so two runs with
# the same seed drift apart. Deterministic kernels fix the order; measured at no clear cost in speed.
# This must happen before the first CUDA operation: cuBLAS reads its workspace setting once.
deterministic = ckpt["train"].get("deterministic", False) if ckpt else args.deterministic
if deterministic:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"    # cuBLAS repeats its sums exactly only with a fixed workspace
    torch.use_deterministic_algorithms(True)             # an op with no deterministic version raises an error

# The GPU if torch finds one. Without CUDA the run goes on the CPU: fp32 instead of bf16, no torch.compile,
# far too slow for a real model. That path is for the tests and for trying the loop on a tiny model.
# Chosen here, below the deterministic setup, so that nothing has asked CUDA anything before that setup.
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cpu":     # said aloud: with a GPU that torch does not see, the log would look the same, only slower
    print("note: no CUDA found, training on the CPU in fp32 without torch.compile: only for tests and tiny models")
    args.compile = False
# The random generators are part of a checkpoint, and the GPU has its own: a run continues only where it started.
if ckpt and ("cuda" in ckpt["rng"]) != (device == "cuda"):
    parser.error(f"{ckpt_last.name} was trained on the {'GPU' if 'cuda' in ckpt['rng'] else 'CPU'} and this "
                 f"machine would continue it on the {'GPU' if device == 'cuda' else 'CPU'}: not the same run")

if args.compile and importlib.util.find_spec("triton") is None:
    print("torch.compile needs Triton (on Windows: uv pip install triton-windows), running without it")
    args.compile = False

torch.manual_seed(args.seed)
torch.set_float32_matmul_precision("high")

def get_lr(it):
    if it < warmup:                                  # linear warmup
        return max_lr * (it + 1) / warmup
    if it >= max_iters:                              # end of decay; also max_iters == warmup, where ratio divides by 0
        return min_lr
    ratio = (it - warmup) / (max_iters - warmup)     # cosine decay
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * ratio))

def get_batch(data, ix=None, T=None, B=None):
    """Random windows for training; estimate_loss passes its fixed windows as `ix`.
    T, B: window length and number of windows, by default the block size and the batch size."""
    T = T or cfg.block_size
    if ix is None:
        ix = torch.randint(len(data) - T - 1, (B or batch_size,)).tolist()   # torch RNG: saved in checkpoints
    # one read of T+1 tokens per window: x is the window, y the same window shifted by one
    buf = torch.from_numpy(np.stack([data[i:i + T + 1] for i in ix]).astype(np.int64))
    if device == "cuda":
        buf = buf.pin_memory().to(device, non_blocking=True)   # pinned memory: the copy runs while the CPU moves on
    return buf[:, :-1].contiguous(), buf[:, 1:].contiguous()

EVAL_BATCHES = 50     # batches of windows scored per file at every eval

def fixed_windows(data, n_batches=EVAL_BATCHES):
    """Evenly spaced eval windows over the whole file, the same at every eval."""
    step = (len(data) - cfg.block_size - 1) // (n_batches * batch_size)
    return [i * step for i in range(n_batches * batch_size)]

@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for name, data in eval_sets.items():
        windows = eval_windows[name]
        losses = torch.zeros(len(windows) // batch_size)
        for i in range(len(losses)):
            X, Y = get_batch(data, windows[i * batch_size:(i + 1) * batch_size])
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                _, loss = fwd(X, Y)
            losses[i] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out

def make_optimizer(model):
    # fused: one GPU kernel updates all parameters instead of several small kernels per tensor
    return torch.optim.AdamW(model.parameters(), lr=max_lr, betas=(0.9, 0.95), weight_decay=0.1,
                             fused=device == "cuda")

def replace_retry(tmp, path, tries=10):
    """tmp.replace(path), but on Windows a virus scanner or the search indexer can hold the
    file open for a moment and the rename fails with PermissionError: wait and try again."""
    for attempt in range(1, tries + 1):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == tries:
                raise
            time.sleep(0.1 * attempt)

def save(path, step):
    """Write everything needed to rebuild the model AND to continue training exactly.
    `step` = number of optimizer updates already done."""
    rng = {"cpu": torch.get_rng_state()}
    if device == "cuda":
        rng["cuda"] = torch.cuda.get_rng_state()
    state = {
        "model": model.state_dict(),          # the plain model, not the compiled wrapper
        "optimizer": opt.state_dict(),        # AdamW's moving averages: without them a resume restarts "cold"
        "config": asdict(cfg),                # the instance's real values
        "tokenizer": rel(tok_file, ROOT / "data"),   # which tokenizer this model speaks (sample.py looks in data/)
        "data": rel(data_dir, ROOT),
        "step": step,
        "best_val": best_val,
        "train": dict(batch_size=batch_size, max_iters=max_iters, warmup=warmup,
                      max_lr=max_lr, min_lr=min_lr, eval_every=eval_every, save_every=save_every,
                      deterministic=deterministic, seq_warmup=seq_warmup),
        "history": history,
        "elapsed": time.time() - t0,
        "rng": rng,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    replace_retry(tmp, path)   # atomic: a crash while writing never corrupts the previous file

if ckpt:
    cfg = Config(**ckpt["config"])     # the checkpoint's architecture, not the defaults / command line
    tr = ckpt["train"]                 # same schedule as before the interruption
    batch_size, max_iters, warmup, max_lr, min_lr = (
        tr[k] for k in ("batch_size", "max_iters", "warmup", "max_lr", "min_lr"))
    # same eval and save schedule as before the interruption, so the log keeps its spacing
    eval_every, save_every = tr.get("eval_every", eval_every), tr.get("save_every", save_every)
    seq_warmup = tr.get("seq_warmup", 0)
    model = Arke0(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    opt = make_optimizer(model)
    opt.load_state_dict(ckpt["optimizer"])
    start_step, best_val, history = ckpt["step"], ckpt["best_val"], ckpt["history"]
    t0 = time.time() - ckpt["elapsed"]
    torch.set_rng_state(ckpt["rng"]["cpu"])         # same CPU generator -> get_batch() draws the same batches
    if device == "cuda":
        torch.cuda.set_rng_state(ckpt["rng"]["cuda"])   # same CUDA generator -> same dropout masks
    print(f"resumed {ckpt_last.name} at step {start_step} | best val {best_val:.4f}")
    # said aloud: --resume --max-iters 200000 looks like it makes the run longer, and it does not
    unused = []
    for flag in FROM_CHECKPOINT:
        dest = flag.lstrip("-").replace("-", "_")          # argparse keeps --max-iters as args.max_iters
        if getattr(args, dest) != parser.get_default(dest):
            unused.append(flag)
    if unused:
        print(f"note: --resume takes {', '.join(unused)} from the checkpoint, not from the command line")
else:
    cfg = Config(vocab_size=meta["vocab_size"], block_size=args.block_size, n_layer=args.n_layer,
                 n_embd=args.n_embd, n_head=args.n_head, dropout=args.dropout)
    seq_warmup = args.seq_warmup
    if seq_warmup and cfg.block_size % 2:
        parser.error("--seq-warmup trains on half windows first: --block_size must be even")
    model = Arke0(cfg).to(device)
    opt = make_optimizer(model)
    start_step, best_val = 0, float("inf")
    history = []                                     # one entry per eval, saved to runs/<name>.json
    t0 = time.time()

# The evals take evenly spaced windows from every file (fixed_windows). A file shorter than this gives
# a step of 0 between them: every eval would score one window 50 x batch_size times and print it as
# the loss of the file. (A training window then fits too.)
need = EVAL_BATCHES * batch_size + cfg.block_size + 1
small = [f"{name}.bin ({len(data):,} tokens)" for name, data in eval_sets.items() if len(data) < need]
if small:
    parser.error(f"too little data for {batch_size} x {cfg.block_size} windows: {', '.join(small)}. Every eval takes "
                 f"{EVAL_BATCHES} batches of windows from each file, and for those to start at different tokens "
                 f"a file needs {need:,} tokens")

# Fixed eval windows, chosen once: every eval scores the same text, so a change between two evals
# comes from the model, not from which windows were drawn. Measured on the 118k vs 122k checkpoints:
# random windows ranked them right in 67% of pairs (diff std 0.011), fixed windows in 100% (0.0006).
eval_windows = {name: fixed_windows(data) for name, data in eval_sets.items()}

# compile fuses small GPU ops (layernorm, gelu, adds) into bigger kernels; the first steps are slow
# because it compiles then. Weights stay shared with `model`, which we save and use for generate().
# With --seq-warmup the model sees two window shapes. By default torch.compile answers a second shape by
# compiling a "dynamic" version for any length, which can be slower; dynamic=False compiles each of the two
# shapes separately instead. Without warmup there is one shape and the call is the same as before.
fwd = (torch.compile(model, dynamic=False if seq_warmup else None) if args.compile else model)

n_params = sum(p.numel() for p in model.parameters())   # tied head is counted once
# scaling laws use parameters without the embedding lookup tables
n_params_non_emb = n_params - model.tok_emb.weight.numel() - model.pos_emb.weight.numel()
print(f"config: {asdict(cfg)} | data: {rel(data_dir, ROOT)} | compile: {args.compile} | deterministic: {deterministic}")
print(f"batch: {batch_size} x {cfg.block_size} tokens"
      + (f" | seq warmup: {2 * batch_size} x {cfg.block_size // 2} for the first {seq_warmup} steps" if seq_warmup else ""))
print(f"parameters: {n_params/1e6:.2f}M ({n_params_non_emb/1e6:.2f}M without embeddings)")
print(f"tokens seen at end: {max_iters*batch_size*cfg.block_size/1e6:.0f}M "
      f"({max_iters*batch_size*cfg.block_size/len(train_data):.1f} epochs)")

def write_run_log():
    """runs/<name>.json: settings and loss history so far, rewritten at every stop and at the end."""
    run_log.parent.mkdir(exist_ok=True)
    run_log.write_text(json.dumps({"name": args.name,
                                   "config": asdict(cfg),
                                   "data": rel(data_dir, ROOT),
                                   "params": n_params,
                                   "params_non_emb": n_params_non_emb,
                                   "batch_size": batch_size,
                                   "max_iters": max_iters,
                                   "max_lr": max_lr,
                                   "deterministic": deterministic,
                                   "seq_warmup": seq_warmup,
                                   "train_time": time.time() - t0,
                                   "best_val": best_val,
                                   "history": history}, indent=2))
    return run_log

# When this session ends: --hours / --until set a deadline, Ctrl+C asks for a stop.
# Either way the loop stops at the top of a step, saves <name>_last.pt and exits; --resume continues.
deadline = None
if args.hours is not None:
    deadline = time.time() + args.hours * 3600
if args.until is not None:
    h, m = args.until
    end = datetime.now().replace(hour=h, minute=m, second=0, microsecond=0)
    if end <= datetime.now():
        end += timedelta(days=1)
    deadline = min(deadline, end.timestamp()) if deadline else end.timestamp()
if deadline:
    print(f"this session stops at {datetime.fromtimestamp(deadline):%d.%m %H:%M}")

stop_requested = False
def request_stop(signum, frame):
    """First Ctrl+C: finish the current step, save, exit. A second Ctrl+C quits at once."""
    global stop_requested
    stop_requested = True
    signal.signal(signal.SIGINT, signal.default_int_handler)
    print("\nCtrl+C: saving and stopping at the next step (Ctrl+C again: quit without saving)")
signal.signal(signal.SIGINT, request_stop)

# --overwrite: the old run's latest state and log go now, not when this run first writes them. Until then a
# crash would leave the old <name>_last.pt next to the new <name>.pt, and --resume would continue the old run.
# Here, after everything above has loaded: a command that fails earlier has deleted nothing.
if args.overwrite:
    for old in (ckpt_last, run_log):
        old.unlink(missing_ok=True)

mark_t, mark_it, tok_s = time.time(), start_step, 0.0      # training speed, without eval and saving
for it in range(start_step, max_iters + 1):
    # An eval every eval_every steps, and one of the finished model: max_iters need not be a multiple of
    # eval_every, and without the second part the last steps of such a run would never be scored.
    eval_now = it % eval_every == 0 or it == max_iters
    if eval_now and it > mark_it:
        if device == "cuda":
            torch.cuda.synchronize()                # GPU runs ahead of Python: wait before reading the clock
        tok_s = (it - mark_it) * batch_size * cfg.block_size / (time.time() - mark_t)

    # Save here, before eval and the update: the file then means "it updates done",
    # and a resume starts this loop at exactly the same `it`. At it == start_step
    # that state is already on disk (or is the untrained model).
    if it % save_every == 0 and it > start_step:
        save(ckpt_last, it)

    if args.stop_at is not None and it == args.stop_at:
        print(f"--stop-at {it}: quitting without finishing")
        raise SystemExit

    if stop_requested or (deadline and time.time() >= deadline):
        if it > start_step and it % save_every != 0:   # a multiple of save_every was saved just above
            save(ckpt_last, it)
        write_run_log()
        print(f"stopped at step {it}/{max_iters}, continue with: train.py --name {args.name} --resume")
        raise SystemExit

    lr = get_lr(it)
    for group in opt.param_groups:
        group["lr"] = lr

    if eval_now:
        l = estimate_loss()
        history.append({"step": it, **l, "lr": lr, "time": time.time() - t0, "tok_s": tok_s})
        # loss per character: a fair TR vs EN comparison, since a token covers a different amount of text
        per_lang = "".join(f" | {s} {l['val_' + s] * v['tokens'] / v['chars']:.3f}/ch"
                           for s, v in val_sources.items())
        print(f"step {it:5d} | train {l['train']:.4f} | val {l['val']:.4f}{per_lang} "
              f"| lr {lr:.1e} | {tok_s/1e3:5.0f}k tok/s | {time.time()-t0:.0f}s")
        if l["val"] < best_val:
            best_val = l["val"]
            save(ckpt_best, it)
        mark_t, mark_it = time.time(), it

    if it == max_iters:        # the last step only evaluates
        break

    if it < seq_warmup:      # sequence length warmup: half-length windows, twice as many (same tokens per step)
        X, Y = get_batch(train_data, T=cfg.block_size // 2, B=2 * batch_size)
    else:
        X, Y = get_batch(train_data)
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
        _, loss = fwd(X, Y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

save(ckpt_last, max_iters)
print(f"saved: {ckpt_last.name} | best: {ckpt_best.name} (val {best_val:.4f})")
print("log:", write_run_log())

start = torch.zeros((1, 1), dtype=torch.long, device=device)
model.eval()     # estimate_loss leaves the model in train mode: without this, dropout stays on while sampling
out = model.generate(start, 300, temperature=0.8, top_k=50)[0].tolist()
print("\n--- Arke speaks ---")
print(tok.decode(out, skip_special_tokens=False).replace("<|endoftext|>", "\n\n<|endoftext|>\n\n"))
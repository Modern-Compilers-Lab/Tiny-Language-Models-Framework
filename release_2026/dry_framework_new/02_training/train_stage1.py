#!/usr/bin/env python3
"""
Train one TinyPy tracing model from scratch at one variable-name diversity, one
1M-snippet shard at a time (24 shards = 24M snippets, a single epoch).

    torchrun --standalone --nproc-per-node=4 train_stage1.py --pct 0.5 \
        --data-dir DATA --device-ids 0 1 2 3 --base-seed 2345 \
        --out-dir RUNS/run_stage1_pct0.5_seed2345 --skip-eval

After every shard the trainer saves checkpoints/shard{NNN}.pt (model + optimizer +
position, nothing overwritten). Without --skip-eval it also runs a hard-match
generative eval on the 1024 ID and OOD test sets and appends a row to results.csv.
run_all.sh passes --skip-eval and scores every checkpoint offline instead
(03_evaluation/eval_checkpoint.py), so evaluation runs in parallel across GPUs.

The seed changes only the initialisation: shards are consumed sequentially with no
shuffling, so every seed sees identical tokens in an identical order.

Sampling is SEQUENTIAL and exhaustive. Every token in every shard is consumed
exactly once as a training target. Two details make that true:

  * sequence starts step by block_size; if the final stride would leave a tail
    shorter than block_size+1, one extra sequence is anchored to the END of the
    shard. It overlaps the previous one rather than padding, so no token is
    dropped and no fake token is invented.
  * the last global batch of a shard is topped up by wrapping to the start of
    the shard's sequence list, keeping tensor shapes static for torch.compile.
    The duplicated sequences are counted in the log.
"""

import argparse
import csv
import datetime
from contextlib import nullcontext as _nullcontext
import inspect
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from tinypy_tokenizer import TinypyTokenizer
import eval_harness


# -----------------------------------------------------------------------------
# Args
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="TinyPy trainer (one diversity, one seed)")
parser.add_argument("--pct", type=str, default="0.5",
                    help="ID diversity percentage label, matches the filenames")
parser.add_argument("--data-dir", type=str, default="../data")
parser.add_argument("--shard-tag", type=str, default="1M")
parser.add_argument("--num-shards", type=int, default=None,
                    help="limit the number of shards (default: all found)")
parser.add_argument("--out-dir", type=str, default=None)
parser.add_argument("--device-ids", type=int, nargs="+", default=[0, 1, 2, 3])
parser.add_argument("--batch-size", type=int, default=512, help="sequences per step, global")
parser.add_argument("--block-size", type=int, default=512)
parser.add_argument("--eval-batch-size", type=int, default=64)
parser.add_argument("--eval-limit", type=int, default=1024)
parser.add_argument("--skip-eval", action="store_true")
parser.add_argument("--base-seed", type=int, default=1)
parser.add_argument("--no-compile", action="store_true")
parser.add_argument("--grad-accum", type=int, default=1,
                    help="micro-batches per optimizer step and process; the global batch "
                         "stays --batch-size, so 1 GPU x 4 equals the paper's 4 GPUs x 1")
parser.add_argument("--resume", action="store_true",
                    help="continue from the last checkpoints/shardNNN.pt of --out-dir; the data "
                         "order is fixed and nothing else is random, so this is the same run")
args = parser.parse_args()

script_dir = os.path.dirname(os.path.abspath(__file__))
out_dir = args.out_dir or os.path.join(script_dir, f"run_stage1_pct{args.pct}")

deviceids = args.device_ids


# -----------------------------------------------------------------------------
# DDP setup
# -----------------------------------------------------------------------------
ddp = int(os.environ.get('RANK', -1)) != -1

if ddp:
    from torch.distributed import init_process_group, destroy_process_group
    assert torch.cuda.is_available()
    init_process_group(backend='nccl', timeout=datetime.timedelta(minutes=120))
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    assert ddp_world_size == len(deviceids), \
        f"world size {ddp_world_size} != len(--device-ids) {len(deviceids)}"
    device = f'cuda:{deviceids[ddp_rank]}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0
    seed_offset = ddp_rank
else:
    assert len(deviceids) == 1, "single-process run needs exactly one device id"
    master_process = True
    ddp_rank = 0
    seed_offset = 0
    ddp_world_size = 1
    device = f'cuda:{deviceids[0]}'
    torch.cuda.set_device(device)


# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
if master_process:
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "evals"), exist_ok=True)
    log_file = open(os.path.join(out_dir, "train.log"), "a")
    pbar_recept_string = " " * 220 + "\n"
    log_file.write(pbar_recept_string * 2)
    log_file.flush()

    def log(s, p_level=None):
        if p_level in (1, 2):
            offset = 0 if p_level == 1 else len(pbar_recept_string)
            log_file.seek(offset, 0)
            log_file.write(pbar_recept_string)
            log_file.seek(offset, 0)
            log_file.write(s)
            log_file.seek(0, 2)
            sys.stdout.write("\r" + s)
            sys.stdout.flush()
        else:
            log_file.write('\n' + s + '\n')
            sys.stdout.write("\r" + " " * 220 + "\r")
            print(s)
        log_file.flush()

    batch_log = open(os.path.join(out_dir, "batch_loss.log"), "a")
else:
    def log(s, p_level=None):
        pass


def convert_seconds(seconds):
    seconds = int(seconds)
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return (days, hours, minutes, seconds)


def human_readable(num):
    magnitude = 0
    while abs(num) >= 1000:
        magnitude += 1
        num /= 1000.0
    return '%.0f%s' % (num, ['', 'K', 'M', 'G', 'T', 'P'][magnitude])


# -----------------------------------------------------------------------------
# Seeds
# -----------------------------------------------------------------------------
seed = args.base_seed + seed_offset
torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)


# -----------------------------------------------------------------------------
# Hyperparameters
# -----------------------------------------------------------------------------
block_size = args.block_size
n_embd = 384
n_head = 16
n_layer = 12
dropout = 0.0

tokenizer = TinypyTokenizer()
vocab_size = tokenizer.vocab_size

batch_size = args.batch_size
grad_accum = args.grad_accum
assert batch_size % (ddp_world_size * grad_accum) == 0
microbatch_size = batch_size // (ddp_world_size * grad_accum)

learning_rate = 1e-3
decay_lr = True
min_lr = learning_rate * 0.1
beta1, beta2 = 0.9, 0.95
weight_decay = 1e-1
grad_clip = 1.0
compile_model = not args.no_compile
compile_mode = 'default'


# -----------------------------------------------------------------------------
# Shard discovery
# -----------------------------------------------------------------------------
def find_shards(data_dir, shard_tag, pct):
    shards = []
    i = 0
    while True:
        p = os.path.join(data_dir, f"{shard_tag}_{pct}_{i:03d}_train.bin")
        if not os.path.exists(p):
            break
        shards.append(p)
        i += 1
    return shards


shard_paths = find_shards(args.data_dir, args.shard_tag, args.pct)
if args.num_shards:
    shard_paths = shard_paths[:args.num_shards]
if not shard_paths:
    raise FileNotFoundError(
        f"no shards matching {args.shard_tag}_{args.pct}_NNN_train.bin in {args.data_dir}")

shard_token_counts = [os.path.getsize(p) for p in shard_paths]


def sequence_starts(n_tokens, block_size):
    """Every token becomes a target exactly once. The final sequence is anchored
    to the end of the shard instead of being padded, so it may overlap its
    predecessor."""
    last_start = n_tokens - block_size - 1
    if last_start < 0:
        return np.array([], dtype=np.int64)
    starts = np.arange(0, last_start + 1, block_size, dtype=np.int64)
    if starts[-1] != last_start:
        starts = np.append(starts, last_start)
    return starts


shard_seq_counts = [len(sequence_starts(n, block_size)) for n in shard_token_counts]
shard_iters = [int(math.ceil(s / batch_size)) for s in shard_seq_counts]
max_iters = sum(shard_iters)

warmup_iters = int(0.1 * max_iters)
lr_decay_iters = max_iters

if master_process:
    log("=" * 72)
    log(f"stage 1 | pct={args.pct} | {len(shard_paths)} shards | "
        f"world size {ddp_world_size} on devices {deviceids}")
    log(f"tokens per shard: {[human_readable(t) for t in shard_token_counts]}")
    log(f"sequences per shard: {shard_seq_counts}")
    log(f"iters per shard: {shard_iters} | total {max_iters}")
    log(f"global batch {batch_size} seq x {block_size} tok = "
        f"{batch_size*block_size} tokens/step "
        f"({ddp_world_size} process(es) x {grad_accum} micro-batch(es) of {microbatch_size})")
    log(f"vocab size {vocab_size}")


# -----------------------------------------------------------------------------
# Model (training version, no KV cache)
# -----------------------------------------------------------------------------
def get_alibi_slope(num_heads):
    x = (2 ** 8) ** (1 / num_heads)
    return torch.tensor([1 / x ** (i + 1) for i in range(num_heads)])


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.n_embd = n_embd
        self.head_size = n_embd // n_head
        self.dropout_p = dropout
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("m", get_alibi_slope(n_head).view(1, n_head, 1, 1))
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.view(B, T, 3, self.n_head, self.head_size).permute(2, 0, 3, 1, 4)

        pos = torch.arange(T, device=x.device)
        relative_pos = pos[None, :] - pos[:, None]
        dist_ = -torch.abs(relative_pos).view(1, 1, T, T)
        alibi_bias = self.m * dist_
        causal = torch.triu(
            torch.full((T, T), float("-inf"), device=x.device), diagonal=1
        ).view(1, 1, T, T)
        attn_mask = alibi_bias + causal

        if self.flash:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask,
                dropout_p=self.dropout_p if self.training else 0,
                is_causal=False)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = F.softmax(att + attn_mask, dim=-1)
            att = self.dropout(att)
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.dropout(self.c_proj(y))


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd, bias=False),
            nn.SiLU(),
            nn.Linear(4 * n_embd, n_embd, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.sa = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.RMSNorm(normalized_shape=n_embd, eps=1e-5)
        self.ln2 = nn.RMSNorm(normalized_shape=n_embd, eps=1e-5)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd, bias=False)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        x = self.token_embedding_table(idx)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        if targets is None:
            return logits, None
        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss


model = GPT()
model.to(device)

if master_process:
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"model has {human_readable(n_params)} trainable parameters")

train_model = model
if ddp:
    train_model = DDP(train_model, device_ids=[deviceids[ddp_rank]])
if compile_model:
    if master_process:
        log(f"compiling with mode {compile_mode} ...")
    train_model = torch.compile(train_model, mode=compile_mode)


# -----------------------------------------------------------------------------
# Optimizer
# -----------------------------------------------------------------------------
param_dict = {pn: p for pn, p in train_model.named_parameters() if p.requires_grad}
decay_params = [p for _, p in param_dict.items() if p.dim() >= 2]
nodecay_params = [p for _, p in param_dict.items() if p.dim() < 2]
optim_groups = [
    {'params': decay_params, 'weight_decay': weight_decay},
    {'params': nodecay_params, 'weight_decay': 0.0},
]
fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
use_fused = fused_available and ('cuda' in device)
optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=(beta1, beta2),
                              **(dict(fused=True) if use_fused else dict()))
if master_process:
    log(f"using fused AdamW: {use_fused}")

torch.set_float32_matmul_precision('high')


# -----------------------------------------------------------------------------
# Resume from the last shard checkpoint
# -----------------------------------------------------------------------------
start_shard = 0
resumed = None
if args.resume:
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    done = sorted(f for f in (os.listdir(ckpt_dir) if os.path.isdir(ckpt_dir) else [])
                  if f.startswith("shard") and f.endswith(".pt"))
    if done:
        resumed = torch.load(os.path.join(ckpt_dir, done[-1]), map_location=device,
                             weights_only=False)
        if resumed["max_iters"] != max_iters or str(resumed["pct"]) != str(args.pct):
            raise ValueError(f"{done[-1]} was written by another configuration")
        model.load_state_dict(resumed["model"])
        optimizer.load_state_dict(resumed["optimizer"])
        start_shard = resumed["shard_idx"] + 1
        if master_process:
            log(f"resumed from {done[-1]}: next shard {start_shard}, "
                f"iteration {resumed['global_iter']}")


def get_lr(it):
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / max(1, lr_decay_iters - warmup_iters)
    decay_ratio = min(max(decay_ratio, 0.0), 1.0)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


# -----------------------------------------------------------------------------
# Batching
# -----------------------------------------------------------------------------
def make_batch(data, starts):
    """starts: 1D array of microbatch_size offsets into the shard."""
    chunk = np.stack([data[s:s + block_size + 1] for s in starts]).astype(np.int64)
    t = torch.from_numpy(chunk)
    x = t[:, :-1].contiguous().to(device, non_blocking=True)
    y = t[:, 1:].contiguous().to(device, non_blocking=True)
    return x, y


# -----------------------------------------------------------------------------
# Eval model (rank 0 only, KV cache, weights refreshed per shard)
# -----------------------------------------------------------------------------
eval_model = None
id_items = ood_items = None

if master_process and not args.skip_eval:
    eval_model = eval_harness.EvalGPT(vocab_size, n_embd, n_head, n_layer,
                                      block_size, dropout=0.0).to(device)
    id_test = os.path.join(args.data_dir, f"1024_{args.pct}_snippets_test_ID.txt")
    ood_test = os.path.join(args.data_dir, "1024_snippets_test_OOD.txt")
    for p in (id_test, ood_test):
        if not os.path.exists(p):
            raise FileNotFoundError(f"test set not found: {p}")
    id_items = eval_harness.load_test_set(id_test, tokenizer, args.eval_limit)
    ood_items = eval_harness.load_test_set(ood_test, tokenizer, args.eval_limit)
    log(f"loaded eval sets: ID {len(id_items)} | OOD {len(ood_items)}")

    results_path = os.path.join(out_dir, "results.csv")
    write_header = not os.path.exists(results_path)
    results_file = open(results_path, "a", newline="")
    results_writer = csv.writer(results_file)
    if write_header:
        results_writer.writerow([
            "shard", "snippets_seen", "tokens_seen", "iters",
            "train_loss_last", "id_hard_acc", "ood_hard_acc",
            "id_hits", "ood_hits", "n_eval", "eval_seconds", "wall_seconds",
        ])
        results_file.flush()


def run_shard_eval(shard_idx):
    """Rank 0 only. Copies live weights into the KV-cache model and scores."""
    eval_model.load_state_dict(model.state_dict())
    eval_model.eval()
    id_res = eval_harness.run_hard_match(
        eval_model, id_items, tokenizer, device, block_size,
        batch_size=args.eval_batch_size, log_fn=lambda s: log(s, p_level=2),
        tag=f"shard{shard_idx:03d}/ID",
        dump_csv_path=os.path.join(out_dir, "evals", f"shard{shard_idx:03d}_ID.csv"))
    ood_res = eval_harness.run_hard_match(
        eval_model, ood_items, tokenizer, device, block_size,
        batch_size=args.eval_batch_size, log_fn=lambda s: log(s, p_level=2),
        tag=f"shard{shard_idx:03d}/OOD",
        dump_csv_path=os.path.join(out_dir, "evals", f"shard{shard_idx:03d}_OOD.csv"))
    return id_res, ood_res


# -----------------------------------------------------------------------------
# Training loop
# -----------------------------------------------------------------------------
train_start_time = time.time()
global_iter = 0
snippets_seen = 0
tokens_seen = 0
if resumed is not None:
    global_iter = resumed["global_iter"]
    snippets_seen = resumed["snippets_seen"]
    tokens_seen = resumed["tokens_seen"]
    del resumed
sep_id = tokenizer.encod_map['\n\n']

nb_time_samples = 0
deltatimes = 0.0
tl_warmup_iters = 0
tl_max_warmup_iters = 20
last_loss = float('nan')

for shard_idx, shard_path in enumerate(shard_paths):
    if shard_idx < start_shard:
        continue
    data = np.memmap(shard_path, dtype=np.uint8, mode="r")
    starts = sequence_starts(len(data), block_size)
    n_seq = len(starts)
    n_iters = shard_iters[shard_idx]

    # Top up the final global batch by wrapping, so shapes stay static.
    padded = batch_size * n_iters
    n_wrapped = padded - n_seq
    if n_wrapped > 0:
        starts = np.concatenate([starts, starts[:n_wrapped]])

    if master_process:
        log("")
        log(f"--- shard {shard_idx:03d}/{len(shard_paths)-1}: "
            f"{os.path.basename(shard_path)} | {human_readable(len(data))} tokens "
            f"| {n_seq} sequences | {n_iters} iters | {n_wrapped} wrapped seq "
            f"({n_wrapped/padded*100:.3f}%)")

    shard_start_time = time.time()

    for local_iter in range(n_iters):
        past = time.time()
        optimizer.zero_grad(set_to_none=True)

        # The global batch is starts[local_iter*batch_size : +batch_size] whatever the
        # number of processes and micro-batches; each (rank, micro) pair takes one slice.
        # The loss is a mean over tokens, so dividing by grad_accum gives the gradient of
        # the mean over the global batch, as with one large batch.
        micro_loss = torch.zeros((), device=device)
        for micro in range(grad_accum):
            base = (local_iter * batch_size
                    + (ddp_rank * grad_accum + micro) * microbatch_size)
            my_starts = starts[base:base + microbatch_size]
            xb, yb = make_batch(data, my_starts)
            sync = (not ddp) or micro == grad_accum - 1
            ctx = train_model.no_sync() if (ddp and not sync and hasattr(train_model, "no_sync")) \
                else _nullcontext()
            with ctx:
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    logits, loss = train_model(xb, yb)
                (loss / grad_accum).backward()
            micro_loss += loss.detach() / grad_accum

        if grad_clip != 0.0:
            torch.nn.utils.clip_grad_norm_(train_model.parameters(), grad_clip)

        if ddp:
            dist.all_reduce(micro_loss, op=dist.ReduceOp.AVG)

        lr = get_lr(global_iter) if decay_lr else learning_rate
        for pg in optimizer.param_groups:
            pg['lr'] = lr
        optimizer.step()

        global_iter += 1
        tokens_seen += batch_size * block_size
        present = time.time()

        if master_process:
            last_loss = micro_loss.item()
            dt = present - past
            if tl_warmup_iters <= tl_max_warmup_iters:
                tl_warmup_iters += 1
                log_dt = dt
            else:
                deltatimes += dt
                nb_time_samples += 1
                log_dt = deltatimes / nb_time_samples
            msg = (f"|SH {shard_idx:03d}|LOSS {last_loss:.4f}"
                   f"|TPS {int(batch_size*block_size/dt):8}"
                   f"|IT {global_iter}/{max_iters}"
                   f"|COMP {global_iter/max_iters:.1%}"
                   f"|LR {lr:.2e}|SPD {dt*1000:.1f}ms"
                   f"|ET {convert_seconds((max_iters-global_iter)*log_dt)}")
            log(msg, p_level=1)
            batch_log.write(f"{last_loss:.5f}\n")

    # ---- end of shard ----
    shard_seconds = time.time() - shard_start_time
    if ddp:
        dist.barrier()

    if master_process:
        snippets_seen += int(np.count_nonzero(np.asarray(data) == sep_id))
        ckpt_dir = os.path.join(out_dir, "checkpoints")
        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "shard_idx": shard_idx,
            "global_iter": global_iter,
            "max_iters": max_iters,
            "tokens_seen": tokens_seen,
            "snippets_seen": snippets_seen,
            "pct": args.pct,
            "config": {"n_embd": n_embd, "n_head": n_head, "n_layer": n_layer,
                       "block_size": block_size, "vocab_size": vocab_size},
        }
        torch.save(ckpt, os.path.join(ckpt_dir, f"shard{shard_idx:03d}.pt"))
        log(f"\ncheckpoint saved: shard{shard_idx:03d}.pt "
            f"({snippets_seen} snippets, {human_readable(tokens_seen)} tokens, "
            f"shard took {convert_seconds(shard_seconds)})")

        if not args.skip_eval:
            log(f"evaluating after shard {shard_idx:03d} ...")
            id_res, ood_res = run_shard_eval(shard_idx)
            log(f"SHARD {shard_idx:03d} | ID hard {id_res['hard_acc']*100:.2f}% "
                f"({id_res['hard_hits']}/{id_res['n']}) "
                f"| OOD hard {ood_res['hard_acc']*100:.2f}% "
                f"({ood_res['hard_hits']}/{ood_res['n']})")
            results_writer.writerow([
                shard_idx, snippets_seen, tokens_seen, global_iter,
                f"{last_loss:.5f}", f"{id_res['hard_acc']:.6f}",
                f"{ood_res['hard_acc']:.6f}", id_res['hard_hits'],
                ood_res['hard_hits'], id_res['n'],
                f"{id_res['seconds']+ood_res['seconds']:.1f}",
                f"{time.time()-train_start_time:.1f}",
            ])
            results_file.flush()

    if ddp:
        dist.barrier()

    del data

if ddp:
    dist.barrier()
    destroy_process_group()

if master_process:
    log(f"\nDONE in {convert_seconds(time.time()-train_start_time)} | "
        f"{global_iter} iters | {human_readable(tokens_seen)} tokens")
    batch_log.close()
    if not args.skip_eval:
        results_file.close()
    log_file.close()
"""The training loop: one function, `train`, that reads top to bottom.

    model = models.new("tinytracer-21m", vocab_size=52, seed=1)
    train(model, recipes.TINYTRACER, TokenStream("work/data_p1/train.bin"), out="runs/p1")

Each step: set the learning rate from the schedule, read this process's micro-batches, add up
gradients over them (causal-LM loss, plus KL to the base model and L2-SP when the recipe asks),
clip, and take one optimiser step. The special features are small helpers below the loop.

Files in `out`:
    snapXXX/       Hugging Face snapshots (save_pretrained) at the recipe's snapshot steps
    history.json   one record per step (loss, lr, grad norm, ...) and {"done": true} at the end
    resume.pt      model + optimiser + step + RNG + data position, written at every snapshot,
                   every `resume_every` steps, and when stopping early; deleted when the run ends
Calling `train` again with the same `out` continues from resume.pt and gives the same result as
an uninterrupted run (tests/test_train.py checks this); on a finished `out` it loads the final
snapshot and returns at once.

Several GPUs: when this process sees more than one GPU (and was not started by torchrun),
`train` starts one process per GPU itself and trains with the recipe's DDP/FSDP; the caller's
model gets the trained weights. So an experiment cell with resources gpus=4 trains on 4 GPUs
with no launcher change, and the data a cell generates before training is made once.
CODELAB_TRAIN_GPUS=n uses only the first n GPUs (1 = one process, no DDP).

Under torchrun (WORLD_SIZE > 1) the model is wrapped in DDP (recipe.distributed == "ddp") or
sharded with FSDP2 (== "fsdp"); each process reads its share of every step (data.Batches), so
the loss curve does not depend on the number of processes.
"""
import copy
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import results, runs
from .data import Batches, TokenStream


def train(model, recipe, streams, out, base_model=None, log=print, log_every=50,
          resume_every=None, stop_at_step=None, device=None, tokenizer=None):
    """Train `model` in place with `recipe` on `streams`; snapshots and history go to `out`.

    streams       a TokenStream (or path), or {"main": ..., "replay": ...} for replay
    base_model    the reference for kl_to_base (default: a frozen copy of `model` as given)
    log_every     print and add a row to the run's training.csv every this many steps
    resume_every  also write resume.pt every this many steps (snapshots always write it)
    stop_at_step  stop after this many steps (the schedule is unchanged), keeping resume.pt
    device        default: cuda (this process's GPU) if available, else cpu
    tokenizer     saved into every snapshot folder (save_pretrained), so a snapshot loads alone

    Example:
        model = models.new("tinytracer-5.6m", vocab_size=52, seed=1)
        train(model, TINYTRACER.but(total_steps=100), "work/data_p1/train.bin", "runs/t")
        json.load(open("runs/t/history.json"))["records"][-1]["loss"]
    """
    out = Path(out)
    streams = _as_streams(streams)
    processes = _processes_to_start(recipe, device)
    if processes > 1 and not _finished(out):
        return _train_on_gpus(processes, model, recipe, streams, out, base_model=base_model,
                              log=log, log_every=log_every, resume_every=resume_every,
                              stop_at_step=stop_at_step, tokenizer=tokenizer)
    world, rank, device = _setup_distributed(recipe, device)
    batches = Batches(recipe, streams, world, rank)
    steps = recipe.steps_for(streams["main"].num_tokens)
    snapshots = recipe.snapshot_steps(steps)
    end = min(steps, stop_at_step) if stop_at_step else steps
    say = log if rank == 0 else (lambda *a, **k: None)
    if _finished(out):
        say(f"[train] {out} is finished; loading its final snapshot")
        return _load_final(model, out)

    # ---- the model, its reference copies, adapters, optimiser ----------------------------
    if recipe.dropout is not None:
        _set_dropout(model, recipe.dropout)
    use_cache = None
    if getattr(model, "config", None) is not None and hasattr(model.config, "use_cache"):
        use_cache = model.config.use_cache          # restored in every saved snapshot
        model.config.use_cache = False
    if recipe.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device).train()
    base = _frozen_base(base_model or model, recipe, device) if recipe.kl_to_base else None
    theta0 = ({n: p.detach().clone() for n, p in model.named_parameters() if p.dim() >= 2}
              if recipe.l2sp else None)
    if recipe.lora is not None:
        add_lora(model, recipe.lora)
    raw = model
    model = _wrap_distributed(raw, recipe, world, device)
    optimizers = _make_optimizers(raw, recipe, device)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16,
                              enabled=recipe.precision == "bf16")

    start, history = 0, []
    if (out / "resume.pt").exists():
        start, history = _load_resume(out / "resume.pt", model, raw, optimizers, batches,
                                      recipe, rank, world)
        say(f"[train] resumed {out} at step {start}/{steps}")
    else:
        torch.manual_seed(recipe.seed)
        say(f"[train] {recipe.name} v{recipe.version}: {steps} steps x {recipe.batch} "
            f"sequences x {recipe.context} tokens, {world} process(es) x {batches.accum} "
            f"micro-batch(es) of {batches.micro} -> {out}")

    # ---- the loop -------------------------------------------------------------------------
    t0 = time.time()
    for step in range(start, end):
        factor = recipe.lr_factor(step, steps)
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["base_lr"] * factor
            opt.zero_grad(set_to_none=True)

        micro_batches = [(x.to(device), y.to(device)) for x, y in batches.step(step)]
        if recipe.loss_reduction == "token_mean":
            targets = _global_target_count(micro_batches, world, device)
        ce_sum = kl_sum = penalty = 0.0
        for i, (x, y) in enumerate(micro_batches):
            last = i == len(micro_batches) - 1
            with _gradient_sync(model, last), autocast:
                logits = model(input_ids=x).logits
                ce = _cross_entropy(logits, y)
                if recipe.loss_reduction == "token_mean":
                    weight = (y != -100).sum() * world / targets
                else:
                    weight = 1.0 / len(micro_batches)
                loss = ce * weight
                if base is not None:
                    kl = _kl_to_base(base, x, logits)
                    loss = loss + recipe.kl_to_base * kl / len(micro_batches)
                    kl_sum += kl.item() / len(micro_batches)
                if theta0 is not None and last:       # once per step (r3f_cpt_train2.py:181)
                    pen = _l2sp(raw, theta0)
                    loss = loss + 0.5 * recipe.l2sp * pen
                    penalty = pen.item()
            loss.backward()
            ce_sum += ce.item() * float(weight)
        grad_norm = (torch.nn.utils.clip_grad_norm_(raw.parameters(), recipe.grad_clip)
                     if recipe.grad_clip else torch.tensor(float("nan")))
        for opt in optimizers:
            opt.step()

        record = dict(step=step + 1, loss=_mean_over_processes(ce_sum, world, device),
                      lr=recipe.lr * factor, grad_norm=float(grad_norm),
                      tokens=(step + 1) * recipe.tokens_per_step)
        if base is not None:
            record["kl"] = _mean_over_processes(kl_sum, world, device)
        if theta0 is not None:
            record["l2sp"] = penalty
        if not math.isfinite(record["loss"]):
            raise FloatingPointError(f"non-finite loss at step {step + 1}")
        history.append(record)
        if (step + 1) % log_every == 0 or step == start:
            _log_progress(say, record, steps, t0, step + 1 - start, rank)

        if step + 1 in snapshots:
            _save_snapshot(model, raw, recipe, out / snapshots[step + 1], rank, world,
                           use_cache=use_cache, tokenizer=tokenizer)
        if (step + 1 in snapshots or (resume_every and (step + 1) % resume_every == 0)
                or step + 1 == end) and step + 1 < steps:
            _save_resume(out / "resume.pt", model, raw, optimizers, batches, recipe,
                         step + 1, history, rank, world)
        if rank == 0 and step + 1 in snapshots:
            _write_history(out, recipe, steps, history, done=False)

    # ---- the end --------------------------------------------------------------------------
    if end == steps:
        if rank == 0:
            _write_history(out, recipe, steps, history, done=True,
                           final=snapshots[max(snapshots)])
            if (out / "resume.pt").exists():
                (out / "resume.pt").unlink()
        if recipe.lora is not None:
            merge_lora(raw)
        say(f"[train] done: {out} ({time.time() - t0:.0f} s)")
    _barrier(world)
    return raw


# =========================================================================================
# Loss terms
# =========================================================================================
def _cross_entropy(logits, targets):
    """Mean next-token cross-entropy over the targets that are not -100 (the mask), in fp32."""
    flat = logits.float().reshape(-1, logits.shape[-1])
    total = F.cross_entropy(flat, targets.reshape(-1), ignore_index=-100, reduction="sum")
    return total / (targets != -100).sum().clamp(min=1)


def _kl_to_base(base, inputs, logits):
    """KL(p_base || p_model), mean over every predicted position (R3F
    r3f_cpt_train2.py:172-176: kl_div(..., log_target=True, reduction='batchmean'))."""
    with torch.no_grad():
        base_logp = torch.log_softmax(base(input_ids=inputs).logits.float()
                                      .reshape(-1, logits.shape[-1]), -1)
    logp = torch.log_softmax(logits.float().reshape(-1, logits.shape[-1]), -1)
    return F.kl_div(logp, base_logp, log_target=True, reduction="batchmean")


def _l2sp(model, theta0):
    """sum ||theta - theta_base||^2 over the >= 2-D parameters (R3F r3f_cpt_train2.py:180)."""
    return sum(((p - theta0[n]) ** 2).sum() for n, p in model.named_parameters() if n in theta0)


def _frozen_base(model, recipe, device):
    """A frozen copy of the reference model; bf16 weights in a bf16 recipe (as R3F)."""
    base = copy.deepcopy(model).to(device).eval()
    if recipe.precision == "bf16":
        base = base.to(torch.bfloat16)
    for p in base.parameters():
        p.requires_grad_(False)
    return base


def _global_target_count(micro_batches, world, device):
    count = torch.tensor(float(sum((y != -100).sum().item() for _, y in micro_batches)),
                         device=device)
    if world > 1:
        torch.distributed.all_reduce(count)
    return count.clamp(min=1)


def _mean_over_processes(value, world, device):
    if world == 1:
        return float(value)
    t = torch.tensor(float(value), device=device, dtype=torch.float64)
    torch.distributed.all_reduce(t)
    return float(t) / world


# =========================================================================================
# LoRA (built in; the `peft` package is not installed in our environment)
# =========================================================================================
class LoRALinear(nn.Module):
    """y = base(x) + (alpha / rank) * x A^T B^T; A Kaiming-uniform, B zero, so the adapted model
    starts equal to the base (as both sources: R3F r3f_cpt_train2.py:86-96, Zakaria
    adapt.py:57-87). The update is computed in fp32 (Zakaria's choice)."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        update = (x.to(self.A.dtype) @ self.A.t()) @ self.B.t()
        return out + (self.scale * update).to(out.dtype)


def add_lora(model, lora):
    """Freeze every parameter of `model` and wrap the target Linear layers with adapters.

    Example:
        add_lora(model, LoRA(rank=8, alpha=16, targets=("c_attn",)))
    """
    for p in model.parameters():
        p.requires_grad_(False)
    output = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    wrapped = 0
    for name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if not isinstance(child, nn.Linear) or child is output:
                continue
            if lora.targets is not None and not any(t in full for t in lora.targets):
                continue
            setattr(parent, child_name, LoRALinear(child, lora.rank, lora.alpha))
            wrapped += 1
    if not wrapped:
        raise ValueError("LoRA found no Linear layer to adapt")
    return wrapped


@torch.no_grad()
def merge_lora(model):
    """Fold every adapter into its Linear weight and remove the wrappers (in place)."""
    for name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                child.base.weight += ((child.B @ child.A) * child.scale).to(child.base.weight.dtype)
                setattr(parent, child_name, child.base)
    return model


def _merged_copy(model):
    """A copy with adapters merged (for snapshots), leaving the training model untouched."""
    if not any(isinstance(m, LoRALinear) for m in model.modules()):
        return model
    return merge_lora(copy.deepcopy(model))


# =========================================================================================
# Optimisers: AdamW, or Muon + AdamW (StarCoder runs)
# =========================================================================================
def _make_optimizers(model, recipe, device):
    """AdamW with weight decay on >= 2-D parameters only; with recipe.optimizer == "muon", the
    hidden 2-D matrices go to Muon and embeddings / LM head / norms / biases to AdamW (split rule
    of the StarCoder trainer, library/renaming/lib/train.py:308-321). Each param group keeps its
    peak lr in group["base_lr"]."""
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    muon_params = []
    if recipe.optimizer == "muon":
        if recipe.distributed == "fsdp" and _world() > 1:
            raise ValueError("Muon needs whole matrices; it is not supported with FSDP")
        muon_params = [p for n, p in trainable if p.dim() >= 2
                       and not any(k in n for k in ("wte", "wpe", "lm_head"))]
    chosen = {id(p) for p in muon_params}
    decay = [p for n, p in trainable if p.dim() >= 2 and id(p) not in chosen]
    no_decay = [p for n, p in trainable if p.dim() < 2]
    adamw = torch.optim.AdamW([{"params": decay, "weight_decay": recipe.weight_decay},
                               {"params": no_decay, "weight_decay": 0.0}],
                              lr=recipe.lr, betas=tuple(recipe.betas), eps=recipe.eps,
                              fused=device.type == "cuda")
    optimizers = [adamw]
    if muon_params:
        ns_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() \
            else torch.float32
        optimizers.append(Muon(muon_params, lr=recipe.muon_lr, momentum=recipe.muon_momentum,
                               ns_steps=recipe.muon_ns_steps,
                               weight_decay=recipe.muon_weight_decay, ns_dtype=ns_dtype))
    for opt in optimizers:
        for group in opt.param_groups:
            group["base_lr"] = group["lr"]
    return optimizers


@torch.no_grad()
def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7, dtype=torch.bfloat16):
    """Quintic Newton-Schulz orthogonalisation (copied from the StarCoder trainer
    library/renaming/lib/train.py:257-271, itself from modded-nanogpt)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(dtype)
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


class Muon(torch.optim.Optimizer):
    """Muon (momentum + Newton-Schulz), copied from library/renaming/lib/train.py:274-305."""

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5,
                 weight_decay=0.0, ns_dtype=torch.bfloat16):
        super().__init__(list(params), dict(lr=lr, momentum=momentum, nesterov=nesterov,
                                            ns_steps=ns_steps, weight_decay=weight_decay))
        self.ns_dtype = ns_dtype

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                buf = state["momentum_buffer"]
                buf.mul_(mom).add_(p.grad.float(), alpha=1 - mom)
                update = p.grad.float().lerp(buf, mom) if group["nesterov"] else buf
                o = zeropower_via_newtonschulz5(update, steps=group["ns_steps"], dtype=self.ns_dtype)
                scale = max(1.0, p.size(-2) / p.size(-1)) ** 0.5
                if wd:
                    p.mul_(1 - lr * wd)
                p.add_(o.to(p.dtype), alpha=-lr * scale)


# =========================================================================================
# Distributed: DDP and FSDP2 under torchrun
# =========================================================================================
def _world():
    return int(os.environ.get("WORLD_SIZE", "1"))


def _processes_to_start(recipe, device):
    """How many GPU processes `train` should start itself: every visible GPU (at most
    CODELAB_TRAIN_GPUS), unless already distributed, on a given device, or distributed='none'."""
    if _world() > 1 or device is not None or recipe.distributed == "none" \
            or not torch.cuda.is_available():
        return 1
    n = torch.cuda.device_count()
    limit = os.environ.get("CODELAB_TRAIN_GPUS")
    return max(1, min(n, int(limit))) if limit else n


def _free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _train_on_gpus(processes, model, recipe, streams, out, base_model=None, log=print, **kwargs):
    """Start `processes` training processes (one per GPU, as torchrun would), wait for them,
    and load the trained weights into `model` (final snapshot, or resume.pt after stop_at_step)."""
    import pickle
    import torch.multiprocessing as mp
    try:
        pickle.dumps(log)
    except Exception:                       # a closure cannot go to the other processes
        log = print
    model.to("cpu")
    if base_model is not None:
        base_model.to("cpu")
    port = _free_port()
    log(f"[train] starting {processes} GPU processes (DDP/FSDP per the recipe) for {out}")
    mp.spawn(_gpu_process, nprocs=processes, join=True,
             args=(processes, port, model, recipe, streams, str(out), base_model, log, kwargs,
                   runs.current()))
    if _finished(out):
        _load_final(model, out)
    else:                                   # stopped early: the weights are in resume.pt
        state = torch.load(Path(out) / "resume.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device)


def _gpu_process(rank, world, port, model, recipe, streams, out, base_model, log, kwargs, run):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world),
                      LOCAL_WORLD_SIZE=str(world), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    runs._current = run                     # rank 0 writes the run's training.csv
    # torch.multiprocessing hands every process the SAME shared-memory tensors; each process
    # needs its own copy, or the optimisers of all processes update one set of weights.
    model = copy.deepcopy(model)
    base_model = copy.deepcopy(base_model) if base_model is not None else None
    try:
        train(model, recipe, streams, out, base_model=base_model, log=log, **kwargs)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def _setup_distributed(recipe, device):
    world = _world()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if device is None:
        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if world == 1:
        return 1, 0, device
    if recipe.distributed == "none":
        raise RuntimeError("launched on several processes but recipe.distributed is 'none'")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group("nccl" if device.type == "cuda" else "gloo")
    return world, torch.distributed.get_rank(), device


def _wrap_distributed(model, recipe, world, device):
    if world == 1:
        return model
    if recipe.distributed == "ddp":
        ids = [device.index] if device.type == "cuda" else None
        return nn.parallel.DistributedDataParallel(model, device_ids=ids)
    from torch.distributed.fsdp import fully_shard
    blocks = set(getattr(model, "_no_split_modules", None) or [])
    for module in model.modules():
        if type(module).__name__ in blocks:
            fully_shard(module)
    fully_shard(model)
    return model


def _gradient_sync(model, last):
    """Skip the gradient all-reduce on all but the last micro-batch of a step."""
    if isinstance(model, nn.parallel.DistributedDataParallel):
        return nullcontext() if last else model.no_sync()
    if hasattr(model, "set_requires_gradient_sync"):           # FSDP2
        model.set_requires_gradient_sync(last)
    return nullcontext()


def _is_fsdp(model):
    return hasattr(model, "set_requires_gradient_sync")


def _barrier(world):
    if world > 1:
        torch.distributed.barrier()


# =========================================================================================
# Snapshots, history, resume
# =========================================================================================
def _full_model_state(model, raw):
    """The whole model's state dict (gathered from the shards under FSDP; every rank calls)."""
    if _is_fsdp(model):
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
        return get_model_state_dict(model, options=StateDictOptions(full_state_dict=True,
                                                                    cpu_offload=True))
    return raw.state_dict()


def _save_snapshot(model, raw, recipe, folder, rank, world, use_cache=None, tokenizer=None):
    state = _full_model_state(model, raw)
    if rank == 0:
        folder.mkdir(parents=True, exist_ok=True)
        config = getattr(raw, "config", None)
        training_value = getattr(config, "use_cache", None)
        if use_cache is not None:                   # the snapshot keeps the model's own setting
            config.use_cache = use_cache
        try:
            if _is_fsdp(model):
                raw.save_pretrained(folder, state_dict=state)
            else:
                _merged_copy(raw).save_pretrained(folder)
        finally:
            if use_cache is not None:
                config.use_cache = training_value
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(folder)
        (folder / "recipe.json").write_text(json.dumps(_recipe_dict(recipe), indent=1) + "\n")
    _barrier(world)


def _write_history(out, recipe, steps, history, done, final=None):
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(recipe=_recipe_dict(recipe), steps=steps, done=done, final_snapshot=final,
                   records=history)
    tmp = out / "history.json.tmp"
    tmp.write_text(json.dumps(payload) + "\n")
    os.replace(tmp, out / "history.json")


def _finished(out):
    path = Path(out) / "history.json"
    return path.exists() and json.loads(path.read_text()).get("done", False)


def _load_final(model, out):
    info = json.loads((Path(out) / "history.json").read_text())
    loaded = type(model).from_pretrained(Path(out) / info["final_snapshot"])
    model.load_state_dict(loaded.state_dict())
    return model


def _rng_state():
    return dict(torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def _save_resume(path, model, raw, optimizers, batches, recipe, step, history, rank, world):
    state = _full_model_state(model, raw)
    if _is_fsdp(model):
        from torch.distributed.checkpoint.state_dict import (StateDictOptions,
                                                             get_optimizer_state_dict)
        opts = [get_optimizer_state_dict(model, o, options=StateDictOptions(
            full_state_dict=True, cpu_offload=True)) for o in optimizers]
    else:
        opts = [o.state_dict() for o in optimizers]
    rngs = [_rng_state()]
    if world > 1:                                   # every process's RNG (dropout differs)
        rngs = [None] * world
        torch.distributed.all_gather_object(rngs, _rng_state())
    if rank == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=state, optimizers=opts, step=step, history=history, rng=rngs,
                        batches=batches.state(), recipe=_recipe_dict(recipe), world=world),
                   str(path) + ".tmp")
        os.replace(str(path) + ".tmp", path)
    _barrier(world)


def _load_resume(path, model, raw, optimizers, batches, recipe, rank, world):
    st = torch.load(path, map_location="cpu", weights_only=False)
    if st["recipe"] != _recipe_dict(recipe):
        raise ValueError(f"{path} was written by another recipe; use a new output folder")
    if _is_fsdp(model):
        from torch.distributed.checkpoint.state_dict import (StateDictOptions,
                                                             set_model_state_dict,
                                                             set_optimizer_state_dict)
        options = StateDictOptions(full_state_dict=True)
        set_model_state_dict(model, st["model"], options=options)
        for o, s in zip(optimizers, st["optimizers"]):
            set_optimizer_state_dict(model, o, s, options=options)
    else:
        raw.load_state_dict(st["model"])
        for o, s in zip(optimizers, st["optimizers"]):
            o.load_state_dict(s)
    rng = st["rng"][rank] if st["world"] == world else st["rng"][0]
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(rng["cuda"])
    batches.load_state(st["batches"])
    return st["step"], st["history"]


def _recipe_dict(recipe):
    import dataclasses
    return json.loads(json.dumps(dataclasses.asdict(recipe)))


# =========================================================================================
# Small helpers
# =========================================================================================
def _as_streams(streams):
    if isinstance(streams, dict):
        return {k: v if isinstance(v, TokenStream) else TokenStream(v) for k, v in streams.items()}
    return {"main": streams if isinstance(streams, TokenStream) else TokenStream(streams)}


def _set_dropout(model, p):
    """Set every dropout probability (config fields and nn.Dropout modules) to p."""
    config = getattr(model, "config", None)
    if config is not None:
        for key, value in list(vars(config).items()):
            if ("dropout" in key or "pdrop" in key) and isinstance(value, float):
                setattr(config, key, p)
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = p
        for key, value in list(vars(module).items()):  # rates copied into floats at build time
            if ("dropout" in key or "pdrop" in key) and isinstance(value, float):  # (StarCoder2,
                setattr(module, key, p)                                         #  TinyTracer)


def _log_progress(say, record, steps, t0, done, rank):
    elapsed = time.time() - t0
    say(f"[train] step {record['step']}/{steps} loss {record['loss']:.4f} lr {record['lr']:.2e} "
        f"gn {record['grad_norm']:.2f} {done * 1.0 / max(elapsed, 1e-9):.2f} steps/s")
    if rank == 0 and runs.current() is not None:
        results.add("training.csv", **{k: v for k, v in record.items()})

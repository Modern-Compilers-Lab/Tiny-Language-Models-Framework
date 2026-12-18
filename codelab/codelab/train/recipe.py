"""Recipes: every setting of a training run in one small, printable dataclass.

    from codelab.train import recipes
    print(recipes.TINYTRACER)                                   # every field, readable
    r = recipes.CPT_QWEN.but(lr=1e-4, total_tokens=200_000_000)  # a new recipe (never edit one)

A recipe is a value: it is part of the store key of a trained model, so two runs with the same
recipe, model and data are the same item, and a changed recipe is a different item. The field
`version` is a free label for humans ("1", "2-fixed-warmup"); bump it when you change a named
recipe so old and new runs are told apart in tables.

The named recipes at the bottom are copied from the code that trained our models. Each value
cites its source file and line. A value the sources do not determine is None, with a comment.
"""
import dataclasses
import math
from dataclasses import dataclass, field
from typing import Optional, Tuple, Union

SCHEDULES = ("cosine", "cosine_nanogpt", "linear", "constant")
SAMPLINGS = ("permutation", "random_offset", "sequential")


@dataclass(frozen=True)
class LoRA:
    """Low-rank adapters: y = W x + (alpha / rank) B A x, W frozen, A and B trained.

    targets  substrings of module names to adapt (peft's target_modules), e.g. ("q_proj",
             "v_proj"); None = every nn.Linear inside the transformer blocks, which is what both
             sources do (R3F r3f_cpt_train2.py:98 adapts every Linear under '.layers.';
             Zakaria adapt.py:90 every Linear except the output embedding).
    """
    rank: int = 16
    alpha: float = 32.0
    targets: Optional[Tuple[str, ...]] = None


@dataclass(frozen=True)
class Recipe:
    """Every setting of one training run. All sizes are global (summed over GPUs)."""

    name: str = "custom"            # label only
    version: str = "1"              # label only; bump when a named recipe changes

    # ---- optimiser ------------------------------------------------------------------------
    optimizer: str = "adamw"        # "adamw", or "muon" (Muon on hidden 2-D matrices, AdamW on
                                    # embeddings / LM head / norms / biases, as the StarCoder runs)
    lr: float = 1e-3                # peak learning rate of AdamW
    betas: Tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.1       # applied to parameters with >= 2 dimensions only (all sources)
    muon_lr: float = 0.02           # Muon only: peak learning rate of the hidden matrices
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5          # Newton-Schulz iterations
    muon_weight_decay: float = 0.0
    grad_clip: Optional[float] = 1.0  # max global gradient norm; None = no clipping

    # ---- learning-rate schedule (a factor multiplying lr and muon_lr) ---------------------
    schedule: str = "cosine"        # "cosine": warmup (s+1)/W, then cosine to min_lr_fraction
                                    # "cosine_nanogpt": the same with warmup (s+1)/(W+1) (nanoGPT,
                                    #     the TinyPy trainers)
                                    # "linear": warmup, then linear decay to min_lr_fraction
                                    # "constant": warmup, then flat
    warmup_steps: Optional[int] = None       # W in steps, or ...
    warmup_fraction: Optional[float] = None  # ... W = int(fraction * total steps); neither = 0
    min_lr_fraction: float = 0.1    # final lr = min_lr_fraction * lr

    # ---- batch and budget -----------------------------------------------------------------
    context: int = 512              # tokens per training sequence (each block reads context+1
                                    # tokens: inputs are the first context, targets the last)
    batch_sequences: Optional[int] = 512   # sequences per optimiser step, or ...
    batch_tokens: Optional[int] = None     # ... tokens per step (batch_sequences = this // context)
    micro_batch: Optional[int] = None  # sequences per forward pass per process; gradient
                                       # accumulation = batch / (micro_batch * processes).
                                       # None = the whole per-process batch in one pass.
    total_steps: Optional[int] = None  # budget: steps, or ...
    total_tokens: Optional[int] = None  # ... tokens (steps = tokens // tokens per step), or ...
    epochs: Optional[float] = None      # ... passes over the main stream
                                        # (steps = int(epochs * stream tokens / tokens per step))

    # ---- data -----------------------------------------------------------------------------
    sampling: str = "permutation"   # "permutation": blocks of the stream in a seeded random order
                                    #     (a new order each epoch)
                                    # "random_offset": each micro-batch reads micro_batch
                                    #     consecutive blocks from a random token offset (TinyPy)
                                    # "sequential": blocks in stream order (Aziz's trainer)
    order_seed: Optional[int] = None  # seed of the main stream's order; None = seed
    replay_share: float = 0.0       # exact share of every batch read from the "replay" stream
                                    # (round(share * batch) sequences each step, not sampled)
    replay_order_seed: Optional[int] = None  # None = order_seed + 7 (R3F r3f_cpt_train2.py:131)
    loss_mask: bool = True          # use the stream's mask channel when it has one
    loss_reduction: str = "micro_batch_mean"  # "micro_batch_mean": mean over the target tokens
                                    #     of each micro-batch, averaged over micro-batches (every
                                    #     source); "token_mean": mean over all target tokens of
                                    #     the step (differs only when masks make counts unequal)

    # ---- snapshots ------------------------------------------------------------------------
    snapshots: Union[int, Tuple[float, ...]] = 24  # int N: every max(1, steps // N) steps and at
                                    # the end, as the TinyPy trainers (which therefore write N or
                                    # N+1); tuple: at these fractions of the run, e.g.
                                    # (0.25, 0.5, 0.75, 1.0) -> snap025 ... snap100

    # ---- numerics -------------------------------------------------------------------------
    precision: str = "bf16"         # "bf16": bf16 autocast over fp32 weights; "fp32"
    dropout: Optional[float] = None  # set every dropout probability to this; None = keep the
                                    # model's. 0.0 for continued pretraining (Appendix B).
    gradient_checkpointing: bool = False
    seed: int = 1                   # model initialisation (from scratch) and torch RNG

    # ---- regularisers and adapters (continued pretraining) -------------------------------
    kl_to_base: float = 0.0         # loss += w * KL(p_base || p_model), mean over predicted tokens
    l2sp: float = 0.0               # loss += w/2 * sum ||theta - theta_base||^2 over >= 2-D params
    lora: Optional[LoRA] = None     # train low-rank adapters only

    # ---- parallelism ----------------------------------------------------------------------
    distributed: str = "ddp"        # used when launched with torchrun (WORLD_SIZE > 1):
                                    # "ddp" (below ~4B parameters), "fsdp" (7B), or "none"
                                    # (refuse to run on several processes)

    def __post_init__(self):
        if self.schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}")
        if self.sampling not in SAMPLINGS:
            raise ValueError(f"sampling must be one of {SAMPLINGS}")
        if self.optimizer not in ("adamw", "muon"):
            raise ValueError("optimizer must be 'adamw' or 'muon'")
        if self.precision not in ("fp32", "bf16"):
            raise ValueError("precision must be 'fp32' or 'bf16'")
        if self.distributed not in ("none", "ddp", "fsdp"):
            raise ValueError("distributed must be 'none', 'ddp' or 'fsdp'")
        if self.loss_reduction not in ("micro_batch_mean", "token_mean"):
            raise ValueError("loss_reduction must be 'micro_batch_mean' or 'token_mean'")
        if not 0.0 <= self.replay_share < 1.0:
            raise ValueError("replay_share must be in [0, 1)")
        if self.replay_share and self.sampling == "random_offset":
            raise ValueError("replay needs sampling='permutation' or 'sequential'")
        if (self.batch_sequences is None) == (self.batch_tokens is None):
            raise ValueError("give exactly one of batch_sequences and batch_tokens")

    # ------------------------------------------------------------------ derived values
    def but(self, **changes):
        """A copy with some fields changed (recipes are never edited in place).

        Example:
            r = TINYTRACER.but(seed=2345, snapshots=(0.5, 1.0))
        """
        return dataclasses.replace(self, **changes)

    @property
    def batch(self):
        """Sequences per optimiser step."""
        return self.batch_sequences if self.batch_sequences is not None else \
            self.batch_tokens // self.context

    @property
    def tokens_per_step(self):
        return self.batch * self.context

    @property
    def replay_sequences(self):
        """Replay sequences in every batch (exact, the same every step)."""
        return int(round(self.replay_share * self.batch))

    def steps_for(self, stream_tokens):
        """Number of optimiser steps for a main stream of `stream_tokens` tokens."""
        if self.total_steps is not None:
            return int(self.total_steps)
        if self.total_tokens is not None:
            return int(self.total_tokens) // self.tokens_per_step
        if self.epochs is not None:
            return int(self.epochs * stream_tokens / self.tokens_per_step)
        raise ValueError("the recipe sets no budget: give total_steps, total_tokens or epochs")

    def warmup_for(self, steps):
        if self.warmup_steps is not None:
            return int(self.warmup_steps)
        if self.warmup_fraction is not None:
            return int(self.warmup_fraction * steps)
        return 0

    def lr_factor(self, step, steps):
        """Multiplier of the peak learning rate at 0-based `step` of a `steps`-step run.

        Example:
            TINYTRACER.lr_factor(0, 1000)      # (0 + 1) / (100 + 1)
        """
        w, mf = self.warmup_for(steps), self.min_lr_fraction
        if self.schedule == "constant":
            return min(1.0, (step + 1) / max(w, 1))     # Zakaria training.py:219
        if step < w:
            return (step + 1) / (w + 1) if self.schedule == "cosine_nanogpt" else (step + 1) / w
        if step > steps:
            return mf
        progress = min(1.0, (step - w) / max(1, steps - w))
        if self.schedule == "linear":
            return mf + (1 - mf) * (1 - progress)
        return mf + (1 - mf) * 0.5 * (1 + math.cos(math.pi * progress))

    def snapshot_steps(self, steps):
        """{step: folder name} of the snapshots of a `steps`-step run (steps counted from 1).

        Example:
            TINYTRACER.but(snapshots=(0.5, 1.0)).snapshot_steps(100)   # {50: 'snap050', 100: 'snap100'}
        """
        if isinstance(self.snapshots, int):
            every = max(1, steps // self.snapshots)  # N - 1 regular snapshots, then the last step
            regular = [s for s in range(every, steps + 1, every)][: self.snapshots - 1]
            chosen = sorted(set(regular) | {steps})
        else:
            chosen = sorted({round(f * steps) for f in self.snapshots})
        names = {s: f"snap{round(100 * s / steps):03d}" for s in chosen if s > 0}
        if len(set(names.values())) != len(names):
            raise ValueError("two snapshots round to the same percentage; use fewer snapshots")
        return names


# =========================================================================================
# Named recipes. Sources (paths relative to the project root):
#   OPT = tlmf/release_2026/research_question_2/training/optimus_train_new.py  (Ibrahim)
#   REP = tiny_scale/repro/train.py                                          (our port of OPT)
#   SCT = codelab/experiments/starcoder_paper_experiments/train.py           (ICLR registry wrapper)
#   SCL = codelab/experiments/starcoder_paper_experiments/library/renaming/lib/train.py
#   SCM = codelab/experiments/starcoder_paper_experiments/models.json
#   SCR = codelab/experiments/starcoder_paper_experiments/README.md
#   R3  = supp_code/pretrained/code/r3_cpt_train.py                          (CPT)
#   R3F = supp_code/pretrained/code/r3f_cpt_train2.py   (replay / KL / L2-SP / LoRA variants)
#   JOB = supp_code/pretrained/code/r3_jobs_v2.tsv       (the launched runs, LR 2e-5 queue)
# =========================================================================================

TINYTRACER = Recipe(
    name="tinytracer", version="1",
    optimizer="adamw",
    lr=1e-3,                        # OPT:178, REP:36
    betas=(0.9, 0.95),              # OPT:186-187, REP:37
    eps=1e-8,                       # not set in OPT:444 / REP:157: torch's default
    weight_decay=0.1,               # OPT:188 (>= 2-D only, OPT:432-436)
    grad_clip=1.0,                  # OPT:189
    schedule="cosine_nanogpt",      # OPT:250-261, REP:123-129: warmup (it+1)/(warmup+1)
    warmup_fraction=0.1,            # OPT:181 int(0.1 * max_iters)
    min_lr_fraction=0.1,            # OPT:185
    context=512,                    # OPT:139
    batch_sequences=512,            # OPT:167
    micro_batch=128,                # OPT:169-170 (512 / 4 GPUs), REP:47 (--accum 4)
    epochs=1.0,                     # OPT:174-176 one pass: int(len(train) / (512 * 512))
    sampling="random_offset",       # OPT:203-209: random.randint offset per micro-batch
    order_seed=None,                # = seed (OPT:133-135 seeds python random with the seed)
    snapshots=24,                   # OPT:194 eval_interval = int(max_iters / 24)
    precision="bf16",               # OPT:481
    dropout=0.0,                    # OPT:143
    seed=1,                         # OPT:29 base_seed (the sweeps used other seeds too)
    distributed="ddp",              # OPT: torchrun on 4 GPUs (OPT:32 deviceids)
)

STARCODER_SMALL = Recipe(
    name="starcoder_small", version="1",       # model preset gpt_bigcode-19m
    optimizer="muon",               # SCT:33 '--optimizer muon'; SCR:81
    lr=6e-4,                        # SCL:436 (AdamW part)
    betas=(0.9, 0.95), eps=1e-8,    # SCL:655
    weight_decay=0.1,               # SCL:439
    muon_lr=0.02, muon_momentum=0.95, muon_ns_steps=5, muon_weight_decay=0.0,  # SCL:486-489
    grad_clip=1.0,                  # SCL:440
    schedule="cosine",              # SCL:735-739
    warmup_steps=50,                # SCT:33 round(steps * 0.0125); SCR:81 "50 small"
    min_lr_fraction=0.1,            # SCL:437
    context=1024,                   # SCM:27
    batch_sequences=None, batch_tokens=262144,  # SCM:26 (256 x 1024)
    micro_batch=8,                  # SCT:7 default; SCR:81 "microbatch 8 and accumulation 32"
    total_steps=4000,               # SCM:28
    sampling="permutation",         # SCL:151-154 default_rng(order_seed).permutation
    order_seed=20260918,            # SCL:442
    snapshots=(1.0,),               # SCT:33 '--snapshots 1.0' (SCL default is 25 snapshots)
    precision="bf16",               # SCR:81
    dropout=0.0,                    # SCT:30
    seed=1337,                      # SCR:81 seeds 1337/1338/1339
    distributed="ddp",              # SCL:125
)

STARCODER_158M = STARCODER_SMALL.but(
    name="starcoder_158m",          # model preset gpt_bigcode-158m
    warmup_steps=500,               # SCR:81 "500 large"
    total_steps=40000,              # SCM:68
    micro_batch=None,               # NOT DETERMINED: the large runs' micro-batch is not recorded
                                    # in the sources (SCL:430 default 'auto' = 32 on cards with
                                    # >= 38 GB); it changes only the accumulation order
)

CPT_QWEN = Recipe(
    name="cpt_qwen", version="1",   # base Qwen/Qwen2.5-Coder-0.5B
    optimizer="adamw",
    lr=2e-5,                        # JOB:2 (R3:25 default)
    betas=(0.9, 0.95), eps=1e-8,    # R3:72
    weight_decay=0.1,               # R3:71 (>= 2-D only)
    grad_clip=1.0,                  # R3:111
    schedule="cosine",              # R3:87-91 warmup (s+1)/warmup, cosine to 10%
    warmup_steps=100,               # R3:30
    min_lr_fraction=0.1,            # R3:91
    context=1024,                   # R3:27
    batch_sequences=128,            # R3:28
    micro_batch=16,                 # JOB:2 (R3:29)
    total_tokens=900_000_000,       # JOB:2
    sampling="permutation",         # R3:61 default_rng(seed).permutation(nblk)
    order_seed=None,                # = seed (R3:61)
    replay_order_seed=None,         # = seed + 7 (R3F:131)
    snapshots=(1.0,),               # JOB:2 save-at '-': final model only
    precision="bf16",               # R3:105, fp32 weights R3:50
    dropout=0.0,                    # R3:45-54
    seed=1337,                      # R3:24, JOB:2
    distributed="ddp",              # R3:84
)

CPT_SC2 = CPT_QWEN.but(
    name="cpt_sc2",                 # base bigcode/starcoder2-3b
    micro_batch=8,                  # JOB:8
    gradient_checkpointing=True,    # JOB:8 'gc'
)

RECIPES = {r.name: r for r in (TINYTRACER, STARCODER_SMALL, STARCODER_158M, CPT_QWEN, CPT_SC2)}

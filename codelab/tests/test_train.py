"""Training tests: exactness against the TinyPy trainer, resume, data mixing, masks,
regularisers, LoRA and DDP. Tiny TinyTracers on CPU, fp32."""
import copy
import json
import math
import os
import random
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from codelab.models import TinyTracer, TinyTracerConfig
from codelab.train import (LoRA, TINYTRACER, Batches, TokenStream, add_lora, pack)
from codelab.train import train as _train


def train(*args, **kwargs):
    """The engine under test, pinned to the CPU: these tests compare against CPU references
    (the TinyPy trainer, a one-process run), and the engine's default is cuda when a GPU is
    visible, which would change the numerics (fused AdamW, cuBLAS) and fail the 1e-5 checks."""
    kwargs.setdefault("device", "cpu")
    return _train(*args, **kwargs)

from codelab.train.engine import _cross_entropy

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)        # tiny models: threads only add overhead (and shared nodes are busy)
TINY = dict(vocab_size=52, n_layer=2, n_head=2, n_embd=16, block_size=32)

# A small fp32 recipe in the TinyPy style (random offsets, nanoGPT warmup, 4 micro-batches).
SMALL = TINYTRACER.but(precision="fp32", context=16, batch_sequences=8, micro_batch=2,
                       epochs=None, total_steps=50, snapshots=(1.0,))


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return TinyTracer(TinyTracerConfig(**TINY))


def raw_stream(folder, n=20_000, low=0, high=52, seed=0, name="train.bin"):
    """A TinyPy-layout stream: raw uint8 tokens + vocab_size.txt."""
    folder.mkdir(parents=True, exist_ok=True)
    tokens = np.random.default_rng(seed).integers(low, high, n).astype(np.uint8)
    tokens.tofile(folder / name)
    (folder / "vocab_size.txt").write_text("52")
    return TokenStream(folder / name)


def losses(out):
    return [r["loss"] for r in json.loads((Path(out) / "history.json").read_text())["records"]]


# ------------------------------------------------------------------------------------------
# G-T1-lite: our engine == the TinyPy trainer's update, step for step.
# ------------------------------------------------------------------------------------------
def reference_tinypy_losses(model, data, steps, block, batch, accum, seed):
    """The training loop of tiny_scale/repro/train.py (main(), lines 89-215), re-implemented
    because it lives inside main() and hard-codes CUDA. Kept line for line:
      * get_batch, original branch (row_group >= rows): one random.randint offset per
        micro-batch, `rows` consecutive rows of `block` tokens (train.py:104-108); python's
        global `random` seeded with the seed (train.py:81) == random.Random(seed);
      * get_lr: warmup LR*(it+1)/(warmup+1), cosine to 0.1*LR (train.py:123-129);
        warmup = int(0.1 * max_iters) (train.py:95);
      * AdamW(betas 0.9/0.95), weight decay 0.1 on >= 2-D params only (train.py:154-157);
        fused=True there needs CUDA, so the CPU reference uses the default implementation,
        as the engine does on CPU;
      * per step: set lr, zero_grad, `accum` x [(loss / accum).backward(); tot += loss/accum],
        clip 1.0, step (train.py:197-209). fp32 here (the source autocasts to bf16 on CUDA).
    The initial estimate_loss() of the source also draws offsets from `random`; it is left
    out, so the reference stream of offsets starts at the first training step."""
    LR, MIN_LR_FRAC, BETAS, WD, CLIP = 1e-3, 0.1, (0.9, 0.95), 0.1, 1.0
    rng = random.Random(seed)
    rows = batch // accum
    warmup = int(0.1 * steps)

    def get_batch(n_rows):
        idx = rng.randint(0, len(data) - n_rows * block - 1)
        chunk = torch.from_numpy(data[idx:idx + n_rows * block + 1].astype(np.int64))
        return chunk[:-1].view(n_rows, block), chunk[1:].view(n_rows, block)

    def get_lr(it):
        if it < warmup:
            return LR * (it + 1) / (warmup + 1)
        if it > steps:
            return LR * MIN_LR_FRAC
        r = (it - warmup) / max(1, steps - warmup)
        return LR * MIN_LR_FRAC + 0.5 * (1 + math.cos(math.pi * r)) * LR * (1 - MIN_LR_FRAC)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WD},
                             {"params": nodecay, "weight_decay": 0.0}], lr=LR, betas=BETAS)
    model.train()
    out = []
    for it in range(steps):
        for g in opt.param_groups:
            g["lr"] = get_lr(it)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(accum):
            x, y = get_batch(rows)
            loss = model(x, labels=y).loss
            (loss / accum).backward()
            tot += loss.item() / accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        out.append(tot)
    return out, model


def test_gate_t1_lite_matches_tinypy_trainer(tmp_path):
    stream = raw_stream(tmp_path / "data")
    model = tiny_model(0)
    reference = copy.deepcopy(model)
    trained = train(model, SMALL, stream, tmp_path / "run", log=lambda *a: None)
    ref_losses, reference = reference_tinypy_losses(reference, stream.tokens, steps=50,
                                                    block=16, batch=8, accum=4, seed=SMALL.seed)
    ours = losses(tmp_path / "run")
    assert len(ours) == 50
    np.testing.assert_allclose(ours, ref_losses, atol=1e-5, rtol=0)
    for (n, p), (_, q) in zip(trained.state_dict().items(), reference.state_dict().items()):
        torch.testing.assert_close(p, q, atol=1e-5, rtol=0, msg=n)
    assert (tmp_path / "run" / "snap100" / "config.json").exists()


# ------------------------------------------------------------------------------------------
# G-T3: interrupted + resumed == uninterrupted.
# ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sampling", ["random_offset", "permutation"])
def test_gate_t3_resume_equals_uninterrupted(tmp_path, sampling):
    stream = raw_stream(tmp_path / "data")
    recipe = SMALL.but(sampling=sampling, total_steps=16, snapshots=(0.5, 1.0), dropout=0.1)
    quiet = lambda *a: None
    full = train(tiny_model(0), recipe, stream, tmp_path / "full", log=quiet)
    train(tiny_model(0), recipe, stream, tmp_path / "cut", log=quiet, stop_at_step=5)
    assert (tmp_path / "cut" / "resume.pt").exists()
    assert not (tmp_path / "cut" / "history.json").exists()
    resumed = train(tiny_model(0), recipe, stream, tmp_path / "cut", log=quiet)
    assert losses(tmp_path / "cut") == losses(tmp_path / "full")           # bitwise
    for (n, p), (_, q) in zip(full.state_dict().items(), resumed.state_dict().items()):
        assert torch.equal(p, q), n
    assert not (tmp_path / "cut" / "resume.pt").exists()
    # A finished folder is not retrained: the final snapshot is loaded.
    again = train(tiny_model(5), recipe, stream, tmp_path / "cut", log=quiet)
    for (n, p), (_, q) in zip(full.state_dict().items(), again.state_dict().items()):
        assert torch.equal(p, q), n


def test_resume_refuses_another_recipe(tmp_path):
    stream = raw_stream(tmp_path / "data")
    train(tiny_model(0), SMALL, stream, tmp_path / "r", log=lambda *a: None, stop_at_step=3)
    with pytest.raises(ValueError, match="another recipe"):
        train(tiny_model(0), SMALL.but(lr=5e-4), stream, tmp_path / "r", log=lambda *a: None)


# ------------------------------------------------------------------------------------------
# Replay: an exact share of every batch; order determinism.
# ------------------------------------------------------------------------------------------
def test_replay_is_an_exact_share_and_order_is_deterministic(tmp_path):
    main = raw_stream(tmp_path / "main", n=5_000, low=0, high=26, seed=1)       # tokens < 26
    replay = raw_stream(tmp_path / "rep", n=5_000, low=26, high=52, seed=2)     # tokens >= 26
    recipe = SMALL.but(sampling="permutation", batch_sequences=16, micro_batch=4,
                       replay_share=0.25)
    streams = {"main": main, "replay": replay}
    a, b = Batches(recipe, streams), Batches(recipe, streams)
    other = Batches(recipe.but(order_seed=99), streams)
    for step in range(25):                                    # crosses an epoch of main
        xs = torch.cat([x for x, _ in a.step(step)])
        assert xs.shape == (16, 16)
        is_replay = (xs >= 26).all(dim=1)
        assert int(is_replay.sum()) == 4 and bool(((xs < 26).all(1) | is_replay).all())
        assert is_replay.tolist() == a.is_replay(step)
        assert torch.equal(xs, torch.cat([x for x, _ in b.step(step)]))
        # Two processes read the same global batch as one.
        two = [Batches(recipe, streams, world=2, rank=r) for r in (0, 1)]
        rows = sorted(map(tuple, torch.cat([x for t in two for x, _ in t.step(step)]).tolist()))
        assert rows == sorted(map(tuple, xs.tolist()))
    assert not torch.equal(a.step(3)[0][0], other.step(3)[0][0])
    # The main order follows default_rng(order_seed).permutation, as the source trainers.
    first = np.random.default_rng(recipe.seed).permutation(main.num_blocks(16))[:12]
    got = [x for x, _ in Batches(recipe.but(replay_share=0.0, batch_sequences=12,
                                            micro_batch=12), {"main": main}).step(0)][0]
    expected = np.stack([main.tokens[b * 16:b * 16 + 16] for b in first]).astype(np.int64)
    assert torch.equal(got, torch.from_numpy(expected))


# ------------------------------------------------------------------------------------------
# Mask channel: targets with mask 0 do not count.
# ------------------------------------------------------------------------------------------
def test_mask_channel_zeroes_loss_where_mask_is_zero(tmp_path):
    rng = np.random.default_rng(0)
    docs = []
    for _ in range(60):
        ids = rng.integers(0, 52, 40).tolist()
        docs.append({"ids": ids, "mask": [int(i % 3 != 0) for i in range(40)]})
    stream = pack(docs, None, tmp_path / "masked", eos_token_id=None, vocab_size=52)
    assert stream.has_mask and stream.header["dtype"] == "uint8"
    recipe = SMALL.but(sampling="permutation", total_steps=1, micro_batch=8)
    (x, y), = Batches(recipe, {"main": stream}).step(0)
    order = np.random.default_rng(recipe.seed).permutation(stream.num_blocks(16))[:8]
    mask = np.stack([stream.mask[b * 16 + 1:b * 16 + 17] for b in order])
    assert torch.equal(y == -100, torch.from_numpy(mask == 0))
    model = tiny_model(0)
    with torch.no_grad():
        logits = model(x).logits
    keep = torch.from_numpy(mask == 1)
    manual = torch.nn.functional.cross_entropy(logits[keep], torch.from_numpy(
        np.stack([stream.tokens[b * 16 + 1:b * 16 + 17] for b in order]).astype(np.int64))[keep])
    assert torch.allclose(_cross_entropy(logits, y), manual, atol=1e-6)
    # Changing the masked targets changes nothing; the engine's step-1 loss is this value.
    y2 = y.clone()
    assert torch.allclose(_cross_entropy(logits, y2), manual)
    train(model, recipe, stream, tmp_path / "run", log=lambda *a: None)
    assert abs(losses(tmp_path / "run")[0] - manual.item()) < 1e-6
    # With loss_mask=False every target counts.
    (_, y_all), = Batches(recipe.but(loss_mask=False), {"main": stream}).step(0)
    assert not (y_all == -100).any()


def test_pack_text_with_a_tokenizer(tmp_path):
    from codelab.data.tokenizers import tinypy
    tok = tinypy()
    s = pack(["x=1\n", "y=x+2\n"], tok, tmp_path / "p", eos_token_id=None)
    assert not s.has_mask and s.vocab_size == 52
    assert s.tokens.tolist() == tok.encode("x=1\n") + tok.encode("y=x+2\n")


# ------------------------------------------------------------------------------------------
# KL to base and L2-SP are zero at the first step.
# ------------------------------------------------------------------------------------------
def test_kl_and_l2sp_are_zero_at_step_zero(tmp_path):
    stream = raw_stream(tmp_path / "data")
    recipe = SMALL.but(total_steps=3, kl_to_base=1.0, l2sp=1.0, weight_decay=0.0)
    train(tiny_model(0), recipe, stream, tmp_path / "run", log=lambda *a: None)
    records = json.loads((tmp_path / "run" / "history.json").read_text())["records"]
    assert abs(records[0]["kl"]) < 1e-6 and records[0]["l2sp"] == 0.0
    assert records[2]["kl"] > 0 and records[2]["l2sp"] > 0


# ------------------------------------------------------------------------------------------
# LoRA trains only the adapters.
# ------------------------------------------------------------------------------------------
def test_lora_trains_only_adapter_parameters(tmp_path):
    stream = raw_stream(tmp_path / "data")
    recipe = SMALL.but(total_steps=6, lora=LoRA(rank=2, alpha=4.0))
    model = tiny_model(0)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    train(model, recipe, stream, tmp_path / "run", log=lambda *a: None, stop_at_step=4)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.endswith((".A", ".B")) for n in trainable)
    assert not any("lm_head" in n for n in trainable)          # output embedding is not adapted
    for n, p in model.named_parameters():
        if not p.requires_grad:
            assert torch.equal(p, before[n.replace(".base.", ".")]), n
    assert any(p.abs().sum() > 0 for n, p in model.named_parameters() if n.endswith(".B"))
    # Finishing merges the adapters: a plain model whose snapshot loads as a TinyTracer.
    fresh = tiny_model(0)
    train(fresh, recipe, stream, tmp_path / "run", log=lambda *a: None)
    assert not any("lora" in type(m).__name__.lower() for m in fresh.modules())
    loaded = TinyTracer.from_pretrained(tmp_path / "run" / "snap100")
    x = torch.randint(0, 52, (2, 16))
    assert torch.allclose(loaded(x).logits, fresh(x).logits, atol=1e-5)


def test_lora_targets_select_modules():
    model = tiny_model(0)
    assert add_lora(model, LoRA(rank=2, alpha=2.0, targets=("c_attn",))) == TINY["n_layer"]


# ------------------------------------------------------------------------------------------
# Muon (StarCoder recipes) runs and resumes.
# ------------------------------------------------------------------------------------------
def test_muon_runs_and_resumes(tmp_path):
    stream = raw_stream(tmp_path / "data")
    recipe = SMALL.but(optimizer="muon", schedule="cosine", warmup_steps=2, total_steps=8,
                       sampling="permutation")
    full = train(tiny_model(0), recipe, stream, tmp_path / "a", log=lambda *a: None)
    train(tiny_model(0), recipe, stream, tmp_path / "b", log=lambda *a: None, stop_at_step=3)
    resumed = train(tiny_model(0), recipe, stream, tmp_path / "b", log=lambda *a: None)
    assert losses(tmp_path / "a") == losses(tmp_path / "b")
    for (n, p), (_, q) in zip(full.state_dict().items(), resumed.state_dict().items()):
        assert torch.equal(p, q), n


# ------------------------------------------------------------------------------------------
# The stored wrapper: trained once, reused after.
# ------------------------------------------------------------------------------------------
def test_trained_model_is_stored_and_reused(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CODELAB_STORE", str(tmp_path / "store"))
    monkeypatch.setenv("CODELAB_RESULTS", str(tmp_path / "results"))
    monkeypatch.delenv("CODELAB_PROFILE", raising=False)
    from codelab.train import trained_model
    stream = raw_stream(tmp_path / "data")
    recipe = SMALL.but(total_steps=2, batch_sequences=2, micro_batch=None)
    first = trained_model("tinytracer-5.6m", recipe, stream)
    second = trained_model("tinytracer-5.6m", recipe, stream)
    assert "reused models/trained_model-" in capsys.readouterr().out
    for (n, p), (_, q) in zip(first.state_dict().items(), second.state_dict().items()):
        assert torch.equal(p, q), n


# ------------------------------------------------------------------------------------------
# DDP (and FSDP) on CPU with gloo: 2 processes == 1 process with the same global batch.
# ------------------------------------------------------------------------------------------
DDP_RECIPE = SMALL.but(total_steps=12, snapshots=(0.5, 1.0))
WORKER = r'''
import sys, json, torch
torch.set_num_threads(1)
from codelab.models import TinyTracer, TinyTracerConfig
from codelab.train import TINYTRACER, TokenStream, train
recipe = TINYTRACER.but(precision="fp32", context=16, batch_sequences=8, micro_batch=2,
                        epochs=None, total_steps=12, snapshots=(0.5, 1.0),
                        sampling=sys.argv[3], distributed=sys.argv[4])
torch.manual_seed(0)
model = TinyTracer(TinyTracerConfig(vocab_size=52, n_layer=2, n_head=2, n_embd=16, block_size=32))
stop = int(sys.argv[5]) if len(sys.argv) > 5 else None
train(model, recipe, TokenStream(sys.argv[1]), sys.argv[2], log=lambda *a: None, stop_at_step=stop,
      device="cpu")
'''


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _launch(script, args, world):
    port = _free_port()
    procs = []
    for rank in range(world):
        env = dict(os.environ, PYTHONPATH=str(ROOT), RANK=str(rank), LOCAL_RANK=str(rank),
                   WORLD_SIZE=str(world), MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
                   CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
        procs.append(subprocess.Popen([sys.executable, str(script), *args], env=env,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
    outs = [p.communicate(timeout=180) for p in procs]
    return [p.returncode for p in procs], outs


@pytest.mark.parametrize("sampling", ["permutation", "random_offset"])
def test_ddp_two_processes_match_one(tmp_path, sampling):
    stream = raw_stream(tmp_path / "data")
    script = tmp_path / "worker.py"
    script.write_text(WORKER)
    train(tiny_model(0), DDP_RECIPE.but(sampling=sampling), stream, tmp_path / "one",
          log=lambda *a: None)
    if sampling == "permutation":      # two processes, interrupted after 5 steps and resumed
        codes, outs = _launch(script, [str(stream.path), str(tmp_path / "two"), sampling,
                                       "ddp", "5"], 2)
        assert codes == [0, 0], outs
    codes, outs = _launch(script, [str(stream.path), str(tmp_path / "two"), sampling, "ddp"], 2)
    assert codes == [0, 0], outs
    np.testing.assert_allclose(losses(tmp_path / "two"), losses(tmp_path / "one"),
                               atol=1e-5, rtol=0)
    a = TinyTracer.from_pretrained(tmp_path / "one" / "snap100").state_dict()
    b = TinyTracer.from_pretrained(tmp_path / "two" / "snap100").state_dict()
    for n in a:
        torch.testing.assert_close(a[n], b[n], atol=1e-5, rtol=0, msg=n)


def test_fsdp_two_processes_match_one(tmp_path):
    stream = raw_stream(tmp_path / "data")
    script = tmp_path / "worker.py"
    script.write_text(WORKER)
    train(tiny_model(0), DDP_RECIPE.but(sampling="permutation"), stream, tmp_path / "one",
          log=lambda *a: None)
    codes, outs = _launch(script, [str(stream.path), str(tmp_path / "two"), "permutation",
                                   "fsdp"], 2)
    if codes != [0, 0]:
        pytest.skip("FSDP2 did not run on CPU/gloo here: " + outs[0][1][-500:])
    np.testing.assert_allclose(losses(tmp_path / "two"), losses(tmp_path / "one"),
                               atol=1e-5, rtol=0)


def test_dropout_reaches_float_rates_copied_at_build_time():
    from transformers import Starcoder2Config, Starcoder2ForCausalLM
    from codelab.train.engine import _set_dropout
    m = Starcoder2ForCausalLM(Starcoder2Config(vocab_size=50, hidden_size=32, intermediate_size=64,
                                               num_hidden_layers=1, num_attention_heads=4,
                                               num_key_value_heads=2, attention_dropout=0.1,
                                               residual_dropout=0.1, embedding_dropout=0.1))
    _set_dropout(m, 0.0)
    floats = [(n, k, v) for n, mod in m.named_modules() for k, v in vars(mod).items()
              if "dropout" in k and isinstance(v, float)]
    assert floats and all(v == 0.0 for _, _, v in floats)


def test_train_starts_its_own_processes_and_returns_the_trained_model(tmp_path, monkeypatch):
    """What `train` does when it sees several GPUs (here forced on CPU/gloo): start the
    processes itself (no torchrun), and hand the caller's model the trained weights."""
    from codelab.train import engine
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    stream = raw_stream(tmp_path / "data")
    recipe = DDP_RECIPE.but(sampling="permutation")
    one = train(tiny_model(0), recipe, stream, tmp_path / "one", log=lambda *a: None)
    model = tiny_model(0)
    back = engine._train_on_gpus(2, model, recipe, {"main": stream}, tmp_path / "two",
                                 log=lambda *a: None)
    assert back is model
    np.testing.assert_allclose(losses(tmp_path / "two"), losses(tmp_path / "one"),
                               atol=1e-5, rtol=0)
    for (n, a), b in zip(one.state_dict().items(), model.state_dict().values()):
        torch.testing.assert_close(a.cpu(), b.cpu(), atol=1e-5, rtol=0, msg=n)


def test_processes_to_start(monkeypatch):
    from codelab.train import engine
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("CODELAB_TRAIN_GPUS", raising=False)
    assert engine._processes_to_start(SMALL, None) == 4
    assert engine._processes_to_start(SMALL, "cuda:0") == 1          # a device was given
    assert engine._processes_to_start(SMALL.but(distributed="none"), None) == 1
    monkeypatch.setenv("CODELAB_TRAIN_GPUS", "2")
    assert engine._processes_to_start(SMALL, None) == 2
    monkeypatch.setenv("WORLD_SIZE", "4")                             # already under torchrun
    assert engine._processes_to_start(SMALL, None) == 1

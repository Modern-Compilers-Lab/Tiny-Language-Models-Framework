"""Tests for codelab.models: the TinyTracer port, presets, and the hook-point adapters.

All tests run on CPU with tiny random models. Two optional tests use real checkpoints and skip
when they are absent: an old TinyTracer state dict (gate G-M1; path in CODELAB_LEGACY_CKPT) and
a trained 19M GPT-BigCode folder (CODELAB_HF_MODEL).
"""
import ast
import math
import os
import sys
import warnings
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from codelab import models
from codelab.models import Replace, Scale, hooks, record, run
from codelab.models.tinytracer import TinyTracer, TinyTracerConfig, load_legacy_checkpoint

REPO = Path(__file__).resolve().parents[2]                     # tlmf/
AGENT = REPO.parent                                            # agent_researcher/
R26 = REPO / "release_2026"
EXP4 = R26 / "research_question_1/training/exp4_beta"
SOURCES = {   # (file with the original model code, positional scheme)
    "simple_arch": (R26 / "research_question_2/evaluation/simple_arch.py", "alibi"),
    "optimus_train_rq2": (R26 / "research_question_2/training/optimus_train_new.py", "alibi"),
    "aziz_train_stage1": (R26 / "dry_framework_new/02_training/train_stage1.py", "alibi"),
    "rq1_ape": (EXP4 / "exp4_beta_APE/optimus_train_new.py", "ape"),
    "rq1_rope": (EXP4 / "exp4_beta_RoPE/optimus_train_new.py", "rope"),
    "rq1_rpb": (EXP4 / "exp4_beta_RPB/optimus_train_new.py", "rpb"),
}
REPRO = AGENT / "tiny_scale/repro/model.py"
LEGACY_CKPT = Path(os.environ.get(
    "CODELAB_LEGACY_CKPT", "ckpt_p0.1s_szS/checkpoint_0.20.pth"))  # unpacked from tiny_scale/work/ckpt_p0.1s_szS.tar.zst
HF_MODEL = Path(os.environ.get(
    "CODELAB_HF_MODEL", str(AGENT / "codelab/experiments/small_scale_diversity_starcoder/runs/"
                            "starcoder/plain-s1337/snap100")))
TOL = 5e-5


# ---------------------------------------------------------------------------------------------
# The original model classes, taken unmodified from their scripts
# ---------------------------------------------------------------------------------------------
KEEP = {"get_alibi_slope", "build_rope_cache", "apply_rope", "CausalSelfAttention",
        "MultiHeadAttention", "FeedForward", "Block", "GPT"}


def original_gpt(path, vocab_size, n_layer, n_head, n_embd, block_size=512):
    """Build the GPT class defined in a training/eval script (which cannot be imported: it
    parses arguments and trains at import) by executing only its model definitions, with the
    script's global hyperparameters supplied."""
    tree = ast.parse(Path(path).read_text())
    tree.body = [n for n in tree.body
                 if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in KEEP]
    ns = dict(torch=torch, nn=nn, F=F, math=math, vocab_size=vocab_size, n_layer=n_layer,
              n_head=n_head, n_embd=n_embd, block_size=block_size, dropout=0.0, device="cpu")
    exec(compile(tree, str(path), "exec"), ns)
    return ns["GPT"]().eval()


def randomise(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    return model


def port_of(original, tmp_path, n_head):
    """Our TinyTracer loaded from the original's state dict through load_legacy_checkpoint."""
    f = tmp_path / "ckpt.pth"
    torch.save(original.state_dict(), f)
    return load_legacy_checkpoint(f, n_head=n_head)


@pytest.mark.parametrize("source", sorted(SOURCES))
def test_port_matches_original_source(source, tmp_path):
    path, position = SOURCES[source]
    if not path.exists():
        pytest.skip(f"{path} not present")
    orig = randomise(original_gpt(path, vocab_size=52, n_layer=2, n_head=4, n_embd=32))
    ours = port_of(orig, tmp_path, n_head=4)
    assert ours.config.position == position
    ids = torch.randint(0, 52, (3, 40), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        diff = (ours(ids).logits - orig(ids)[0]).abs().max().item()
    assert diff <= 1e-6, f"{source}: max abs diff {diff}"


def test_port_matches_simple_arch_padding_and_kv_cache(tmp_path):
    """Left-padded prefill and one cached decoding step, as simple_arch.py evaluates."""
    path = SOURCES["simple_arch"][0]
    if not path.exists():
        pytest.skip("simple_arch.py not present")
    orig = randomise(original_gpt(path, vocab_size=52, n_layer=2, n_head=4, n_embd=32))
    ours = port_of(orig, tmp_path, n_head=4)
    ids = torch.randint(1, 52, (2, 12))
    mask = torch.ones(2, 12)
    mask[0, :5] = 0
    nxt = torch.randint(1, 52, (2, 1))
    mask2 = torch.cat([mask, torch.ones(2, 1)], dim=1)
    with torch.no_grad():
        a, kv = orig(ids, attention_mask=mask)
        a2, _ = orig(nxt, past_kvs=kv, attention_mask=mask2)
        out = ours(ids, attention_mask=mask)
        b2 = ours(nxt, attention_mask=mask2, past_key_values=out.past_key_values).logits
    assert (out.logits - a).abs().max() <= 1e-6
    assert (b2 - a2).abs().max() <= 1e-6


def test_port_matches_repro_model(tmp_path):
    if not REPRO.exists():
        pytest.skip("tiny_scale/repro/model.py not present")
    sys.path.insert(0, str(REPRO.parent))
    try:
        import model as repro
    finally:
        sys.path.remove(str(REPRO.parent))
    orig = randomise(repro.GPT(52, n_layer=2, n_head=4, n_embd=32)).eval()
    ours = port_of(orig, tmp_path, n_head=4)
    ids = torch.randint(0, 52, (2, 30))
    with torch.no_grad():
        assert (ours(ids).logits - orig(ids)[0]).abs().max() <= 1e-6


@pytest.mark.skipif(not LEGACY_CKPT.exists(), reason="no legacy TinyTracer checkpoint")
def test_gate_GM1_real_checkpoint():
    """G-M1: logits of an old checkpoint equal the original code's (fp32, atol 1e-6)."""
    ours = load_legacy_checkpoint(LEGACY_CKPT)
    c = ours.config
    orig = original_gpt(SOURCES["simple_arch"][0], c.vocab_size, c.n_layer, c.n_head, c.n_embd)
    orig.load_state_dict(torch.load(LEGACY_CKPT, map_location="cpu", weights_only=True))
    ids = torch.randint(0, c.vocab_size, (4, 256), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        diff = (ours(ids).logits - orig(ids)[0]).abs().max().item()
    print(f"G-M1 {LEGACY_CKPT.name}: {c.n_layer}x{c.n_embd}, {c.n_head} heads, "
          f"max abs logit diff {diff:.3g}")
    assert diff <= 1e-6


def test_save_pretrained_round_trip(tmp_path):
    for position in ("alibi", "rpb", "ape", "rope"):
        m = randomise(TinyTracer(TinyTracerConfig(vocab_size=30, n_layer=2, n_head=2, n_embd=16,
                                                  block_size=64, position=position)))
        m.save_pretrained(tmp_path / position)
        back, tok = models.load(tmp_path / position)
        ids = torch.randint(0, 30, (2, 10))
        with torch.no_grad():
            assert torch.equal(m.eval()(ids).logits, back(ids).logits)
        assert tok is None and back.codelab_precision["weights"] == "float32"


def test_generate_greedy_matches_full_forward():
    m = randomise(TinyTracer(TinyTracerConfig(vocab_size=30, n_layer=2, n_head=2, n_embd=16))).eval()
    prompt = torch.randint(0, 30, (7,))
    out = m.generate_greedy([prompt], 5)[0]
    seq = prompt.clone()
    with torch.no_grad():
        for _ in range(5):
            seq = torch.cat([seq, m(seq[None]).logits[0, -1].argmax().view(1)])
    assert torch.equal(out, seq)


@pytest.mark.parametrize("preset,vocab,millions", [
    ("tinytracer-5.6m", 52, 5.56), ("tinytracer-21m", 52, 21.28),
    ("gpt_bigcode-19m", 49152, 19.13), ("llama-19m", 49152, 18.29),
    ("gpt_neox-19m", 49152, 18.33), ("gpt_bigcode-19m-20l", 49152, 18.92)])
def test_preset_sizes(preset, vocab, millions):
    m = models.new(preset, vocab, seed=0)
    assert round(sum(p.numel() for p in m.parameters()) / 1e6, 2) == millions


# ---------------------------------------------------------------------------------------------
# Hook adapters: one tiny random model per family
# ---------------------------------------------------------------------------------------------
def tiny(kind):
    from transformers import (AutoModelForCausalLM, GPTBigCodeConfig, GPTNeoXConfig, LlamaConfig,
                              MistralConfig, Qwen2Config, Starcoder2Config)
    torch.manual_seed(0)
    if kind.startswith("tinytracer"):
        m = TinyTracer(TinyTracerConfig(vocab_size=50, n_layer=2, n_head=4, n_embd=64,
                                        block_size=64, position=kind.split("-")[1]))
        return randomise(m).eval()
    common = dict(vocab_size=50, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                  intermediate_size=96, max_position_embeddings=64)
    cfg = {
        "llama": lambda: LlamaConfig(**common, num_key_value_heads=2),
        "qwen2": lambda: Qwen2Config(**common, num_key_value_heads=2),
        "mistral": lambda: MistralConfig(**common, num_key_value_heads=2),
        "starcoder2": lambda: Starcoder2Config(**common, num_key_value_heads=2, use_bias=True),
        "gpt_neox": lambda: GPTNeoXConfig(**common, rotary_pct=0.25),
        "gpt_bigcode-mqa": lambda: GPTBigCodeConfig(vocab_size=50, n_embd=64, n_layer=2,
                                                    n_head=4, n_positions=64, multi_query=True),
        "gpt_bigcode-mha": lambda: GPTBigCodeConfig(vocab_size=50, n_embd=64, n_layer=2,
                                                    n_head=4, n_positions=64, multi_query=False),
    }[kind]()
    m = AutoModelForCausalLM.from_config(cfg)
    with torch.no_grad():                        # non-trivial biases and norms
        for name, p in m.named_parameters():
            if name.endswith("bias") or "norm" in name or "ln" in name:
                p.add_(torch.randn_like(p) * 0.1)
    return m.eval()


FAMILIES = ["tinytracer-alibi", "tinytracer-rope", "tinytracer-rpb", "tinytracer-ape", "llama",
            "qwen2", "mistral", "starcoder2", "gpt_bigcode-mqa", "gpt_bigcode-mha", "gpt_neox"]


def plain_logits(model, ids, mask=None):
    with torch.no_grad():
        if mask is None:
            return model(ids).logits
        return model(input_ids=ids, attention_mask=mask).logits


def head_points(layer, H, parts):
    return [f"L{layer}.attn.head{h}.{p}" for h in range(H) for p in parts]


@pytest.fixture(params=FAMILIES)
def fam(request):
    model = tiny(request.param)
    H, G = hooks._head_counts(model)
    rotary = hooks.ADAPTERS[hooks.family(model)].rotary
    return request.param, model, H, G, rotary


IDS = torch.randint(0, 50, (2, 11), generator=torch.Generator().manual_seed(3))


def test_c_run_without_edits_equals_forward(fam):
    name, model, H, G, rotary = fam
    ref = plain_logits(model, IDS)
    assert torch.equal(run(model, IDS), ref)
    # with every layer hooked (attention recomputed head by head) logits still agree
    every = [p for p in models.points(model) if ".attn.head" in p]
    logits, acts = hooks._forward(model, IDS, every)
    assert (logits - ref).abs().max() <= TOL
    assert len(acts) == len(every)


def test_a_reconstruct_attention_from_heads(fam):
    name, model, H, G, rotary = fam
    for layer in range(2):
        plain = record(model, IDS, [f"L{layer}.attn.out"])[f"L{layer}.attn.out"]  # module's own
        acts = record(model, IDS, head_points(layer, H, ("pattern", "value", "output",
                                                         "contribution")) + [f"L{layer}.attn.out"])
        total = 0
        for h in range(H):
            p, v = acts[f"L{layer}.attn.head{h}.pattern"], acts[f"L{layer}.attn.head{h}.value"]
            assert torch.allclose(p.sum(-1), torch.ones(()), atol=1e-5)
            assert torch.triu(p, diagonal=1).abs().max() == 0               # causal
            assert (p @ v - acts[f"L{layer}.attn.head{h}.output"]).abs().max() <= TOL
            total = total + acts[f"L{layer}.attn.head{h}.contribution"]
        assert (total - acts[f"L{layer}.attn.out"]).abs().max() <= TOL
        assert (acts[f"L{layer}.attn.out"] - plain).abs().max() <= TOL


def test_b_every_edit_is_applied(fam):
    name, model, H, G, rotary = fam
    parts = [p for p in hooks.HEAD_PARTS if rotary or not p.endswith("_prerot")]
    edit_points = (head_points(1, H, parts) + [f"L1.attn.kv{g}.{p}" for g in range(G)
                                               for p in ("key", "value")]
                   + [f"L{l}.{p}" for l in range(2) for p in ("resid_pre", "attn.out", "mlp.out",
                                                              "resid_post")]
                   + ["final", "logits"])
    edits = [Scale(p, 1.0) for p in edit_points]
    ref = plain_logits(model, IDS)
    assert (run(model, IDS, edits) - ref).abs().max() <= TOL
    assert all(e.calls >= 1 for e in edits)
    with pytest.raises(RuntimeError, match="never applied"):
        run(model, IDS, [Scale("L7.resid_pre", 0.0)])                # no layer 7
    with pytest.raises(ValueError):
        Scale("L0.attn.head0.banana", 0.0)


def test_b_per_head_edits_change_only_that_head(fam):
    name, model, H, G, rotary = fam
    every = head_points(1, H, ("query", "key", "value", "pattern", "output"))
    clean = record(model, IDS, every)
    for part in ("value", "key", "query", "output"):
        hit = f"L1.attn.head1.{part}"
        acts = record(model, IDS, every, edits=[Scale(hit, 0.0)])
        assert acts[hit].abs().max() == 0
        for h in (0, 2, 3):
            for p in ("value", "key", "pattern", "output"):
                n = f"L1.attn.head{h}.{p}"
                assert torch.equal(acts[n], clean[n]), (hit, n)
    if rotary:   # a pre-rotary key edit reaches that head's rotated key only
        acts = record(model, IDS, every, edits=[Scale("L1.attn.head1.key_prerot", 0.0)])
        assert acts["L1.attn.head1.key"].abs().max() == 0
        assert torch.equal(acts["L1.attn.head0.key"], clean["L1.attn.head0.key"])
    # a group edit reaches exactly the heads of the group
    acts = record(model, IDS, every, edits=[Scale("L1.attn.kv0.value", 0.0)])
    for h in range(H):
        zero = acts[f"L1.attn.head{h}.value"].abs().max() == 0
        assert zero == (h // (H // G) == 0)


def test_b_replace_and_scale_agree(fam):
    name, model, H, G, rotary = fam
    point = "L0.attn.head2.contribution"
    donor = record(model, IDS.flip(1), [point])[point]
    a = run(model, IDS, [Replace(point, donor)])
    assert not torch.allclose(a, plain_logits(model, IDS))
    zero = run(model, IDS, [Replace("L0.attn.head2.output", torch.zeros(()))])
    assert (zero - run(model, IDS, [Scale("L0.attn.head2.output", 0.0)])).abs().max() <= TOL
    # replacing with its own clean value changes nothing
    own = record(model, IDS, ["L1.mlp.out"])["L1.mlp.out"]
    assert (run(model, IDS, [Replace("L1.mlp.out", own)]) - plain_logits(model, IDS)).abs().max() <= TOL


def test_module_escape_hatch_and_aliases(fam):
    name, model, H, G, rotary = fam
    a = hooks.ADAPTERS[hooks.family(model)]
    path = f"module:{a.blocks}.0.{a.mlp}"
    acts = record(model, IDS, [path, "L0.mlp.output", "final_norm", "logits"])
    assert torch.equal(acts[path], acts["L0.mlp.output"])
    assert torch.equal(acts["logits"], plain_logits(model, IDS))


@pytest.mark.parametrize("kind", ["tinytracer-alibi", "llama", "gpt_bigcode-mqa", "gpt_neox"])
def test_left_padding(kind):
    model = tiny(kind)
    mask = torch.ones_like(IDS)
    mask[0, :4] = 0
    inputs = dict(input_ids=IDS, attention_mask=mask)
    ref = plain_logits(model, IDS, mask)
    H, _ = hooks._head_counts(model)
    logits, _ = hooks._forward(model, inputs, head_points(0, H, ("pattern",))
                               + head_points(1, H, ("pattern",)))
    keep = mask.bool()
    assert (logits[keep] - ref[keep]).abs().max() <= TOL


def test_version_warning(monkeypatch):
    model = tiny("tinytracer-alibi")
    monkeypatch.setattr(hooks, "TESTED_TRANSFORMERS", "0.0.0")
    with pytest.warns(UserWarning, match="tested with transformers"):
        run(model, IDS)


@pytest.mark.skipif(not (HF_MODEL / "config.json").exists(), reason="no local HF model")
def test_real_hf_model_standard_checks():
    model, tok = models.load(HF_MODEL, local_files_only=True)
    ids = tok(["def add(a, b):\n    total = a + b\n    return total\n"],
              return_tensors="pt")["input_ids"]
    H, G = hooks._head_counts(model)
    layer = model.config.n_layer - 1
    ref = plain_logits(model, ids)
    assert torch.equal(run(model, ids), ref)
    acts = record(model, ids, head_points(layer, H, ("pattern", "value", "output", "contribution"))
                  + [f"L{layer}.attn.out"])
    total = sum(acts[f"L{layer}.attn.head{h}.contribution"] for h in range(H))
    assert (total - acts[f"L{layer}.attn.out"]).abs().max() <= TOL
    plain = record(model, ids, [f"L{layer}.attn.out"])[f"L{layer}.attn.out"]
    assert (plain - acts[f"L{layer}.attn.out"]).abs().max() <= TOL
    edit = Scale(f"L{layer}.attn.head0.output", 0.0)
    assert not torch.allclose(run(model, ids, [edit]), ref) and edit.calls == 1


# ---------------------------------------------------------------------------------------------
# KV-cached hooked generation (hooks.generate / hooks.Decoder)
# ---------------------------------------------------------------------------------------------
def padded_prompts():
    """Two prompts, the second left-padded by 3 (pad id 0, as evaluate.kinds._left_pad)."""
    ids = torch.randint(1, 50, (2, 7), generator=torch.Generator().manual_seed(1))
    mask = torch.ones_like(ids)
    ids[1, :3], mask[1, :3] = 0, 0
    return ids, mask


def test_cached_generate_without_edits_equals_model_generate(fam):
    name, model, H, G, rotary = fam
    ids, mask = padded_prompts()
    out = hooks.generate(model, {"input_ids": ids, "attention_mask": mask}, 12)
    if name.startswith("tinytracer"):
        ref = model.generate_greedy([ids[0], ids[1, 3:]], 12)
        assert out[0].tolist() == ref[0].tolist() and out[1, 3:].tolist() == ref[1].tolist()
    else:
        model.generation_config.eos_token_id = None          # no early stop: 12 tokens each
        ref = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=12,
                             do_sample=False, num_beams=1, pad_token_id=0)
        assert torch.equal(out, ref)
    # the same through every hook point of layer 1 recorded (a hooked layer, no-op edits)
    noop = [Scale(p, 1.0) for p in head_points(1, H, ("query", "key", "value", "pattern"))]
    assert torch.equal(hooks.generate(model, {"input_ids": ids, "attention_mask": mask}, 12,
                                      noop), out)


def test_cached_generate_with_edits_equals_recompute(fam):
    """Edits restricted to positions (prompt and generated), a SetPattern on generated query
    rows, a group value edit and a per-head key edit: the KV-cached generation writes the same
    tokens as evaluate.kinds' loop that reruns the whole sequence at every step."""
    from codelab.evaluate import kinds
    from codelab.interp import SetPattern, Zero
    name, model, H, G, rotary = fam
    ids, mask = padded_prompts()
    prompts = [ids[0].tolist(), ids[1, 3:].tolist()]
    edit_sets = [
        [Zero("L1.attn.head1.output", positions=[5, 8, 10, 12])],
        [SetPattern("L0.attn.head2.pattern", keys=[3, 5], positions=[9, 11])],
        [SetPattern("L1.attn.head0.pattern", keys=[[1, 4], [4, 6]], positions=[[8], [10, 12]],
                    weight=0.7)],
        [Zero("L0.attn.kv0.value", positions=[2, 9]), Scale("L1.attn.head3.key", 0.0,)],
        [Zero("L0.attn.head0.output", positions=[[7, 9], [3]]), Scale("L1.mlp.out", 0.5),
         Zero("embed", positions=[4])],
    ]
    for edits in edit_sets:
        slow = kinds._hooked_loop(model, prompts, 10, edits, torch.device("cpu"), 0, "argmax")
        fast = hooks.generate(model, {"input_ids": ids, "attention_mask": mask}, 10, edits)
        assert fast[:, 7:].tolist() == slow, (name, [e.point for e in edits])
        assert all(e.calls >= 1 for e in edits)


def test_per_step_edits_hook_a_layer_mid_generation(fam):
    """Edits given per step (a function of the decoder) that start at position 10: the layer
    is hooked from then on, its earlier keys taken from the model's own cache. Same tokens as
    the recompute loop with the equivalent static edits."""
    from codelab.evaluate import kinds
    from codelab.interp import SetPattern, Zero
    name, model, H, G, rotary = fam
    ids, mask = padded_prompts()
    prompts = [ids[0].tolist(), ids[1, 3:].tolist()]
    later = list(range(10, 30))
    static = [Zero("L1.attn.head1.output", positions=later),
              SetPattern("L1.attn.head2.pattern", keys=[2, 5], positions=later)]
    slow = kinds._hooked_loop(model, prompts, 12, static, torch.device("cpu"), 0, "argmax")

    def per_step(dec):
        if dec.length < 10:
            return []
        return [Zero("L1.attn.head1.output", positions=[dec.length]),
                SetPattern("L1.attn.head2.pattern", keys=[2, 5], positions=[dec.length])]
    fast = hooks.generate(model, {"input_ids": ids, "attention_mask": mask}, 12, per_step)
    assert fast[:, 7:].tolist() == slow


def test_decoder_steps_equal_full_run_and_rollback(fam):
    """Incremental logits (prompt, then 1 and 3 tokens) equal one hooked run on the whole
    sequence; rollback + rerun gives the same logits again; edits see absolute offsets."""
    from codelab.interp import Capture, SetPattern, Zero
    name, model, H, G, rotary = fam
    ids, mask = padded_prompts()
    ids = torch.cat((ids, torch.randint(1, 50, (2, 4), generator=torch.Generator().manual_seed(2))), 1)
    mask = torch.cat((mask, torch.ones(2, 4, dtype=torch.long)), 1)
    edits = [Zero("L1.attn.head1.output", positions=[4, 8]),
             SetPattern("L0.attn.head2.pattern", keys=[3, 5], positions=[7, 9])]
    inputs = {"input_ids": ids, "attention_mask": mask}
    if not name.startswith("tinytracer"):
        inputs["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)
    full = run(model, inputs, edits)
    dec = hooks.Decoder(model)
    cap = Capture("L0.attn.head2.pattern", lambda p: torch.tensor(p.shape))
    parts = [dec.forward(ids[:, :7], mask[:, :7], edits + [cap])]
    parts.append(dec.forward(ids[:, 7:8], None, edits + [cap]))
    parts.append(dec.forward(ids[:, 8:], None, edits + [cap]))
    keep = mask.bool()
    assert (torch.cat(parts, 1) - full)[keep].abs().max() <= TOL
    assert [tuple(s.tolist()) for s in cap.values] == [(2, 7, 7), (2, 1, 8), (2, 3, 11)]
    dec.rollback(8)
    again = dec.forward(ids[:, 8:], None, edits)
    assert (again - parts[2]).abs().max() <= TOL


def test_window_and_stop():
    """window larger than the sequence changes nothing; a short window changes the output and
    equals a run whose attention keeps the last `window` keys; stop ends rows."""
    model = tiny("tinytracer-alibi")
    ids, mask = padded_prompts()
    inputs = {"input_ids": ids, "attention_mask": mask}
    plain = hooks.generate(model, inputs, 12)
    assert torch.equal(hooks.generate(model, inputs, 12, window=64), plain)
    short = hooks.generate(model, inputs, 12, window=5)
    s = hooks.Session(record=set(), edits={}, window=5)
    q = torch.randn(1, 4, 9, 16)
    k = torch.randn(1, 4, 9, 16)
    m = model.blocks[0].sa
    out = hooks.attention_by_heads(s, 0, q, k, k.clone(), scale=0.25, w_o=m.c_proj.weight,
                                   b_o=None)
    s2 = hooks.Session(record={"L0.attn.head0.pattern"}, edits={}, window=5)
    hooks.attention_by_heads(s2, 0, q, k, k.clone(), scale=0.25, w_o=m.c_proj.weight, b_o=None)
    pat = s2.acts["L0.attn.head0.pattern"][0]
    assert pat[8, :4].abs().max() == 0 and pat[8, 4:].sum() > 0.99 and out.shape == (1, 9, 64)
    assert short.shape == plain.shape
    stop = int(plain[0, 9])
    stopped = hooks.generate(model, inputs, 12, stop=stop)
    row = stopped[0, 7:].tolist()
    assert stop in row and all(t == stop for t in row[row.index(stop):])


def test_embed_point_and_head_counts(fam):
    name, model, H, G, rotary = fam
    acts = record(model, IDS, ["embed", "L0.resid_pre"])
    assert torch.equal(acts["embed"], acts["L0.resid_pre"])
    assert "embed" in models.points(model)
    a = run(model, IDS, [Scale("embed", 0.0)])
    assert torch.equal(a, run(model, IDS, [Scale("L0.resid_pre", 0.0)]))
    # an edit on embed is seen by L0.resid_pre
    seen = record(model, IDS, ["L0.resid_pre"], edits=[Scale("embed", 2.0)])["L0.resid_pre"]
    assert torch.allclose(seen, 2 * acts["embed"])
    assert hooks.head_counts(model) == (2, H)


def test_generate_stops_at_learned_position_table():
    from codelab.models import hooks
    for position in ("ape", "rpb"):
        m = TinyTracer(TinyTracerConfig(vocab_size=30, n_layer=2, n_head=2, n_embd=16,
                                        block_size=12, position=position)).eval()
        out = hooks.generate(m, torch.randint(0, 30, (2, 8)), 20)
        assert out.shape == (2, 12)                      # 8 prompt + 4, not 8 + 20
        assert hooks.generate(m, torch.randint(0, 30, (1, 12)), 5).shape == (1, 12)


def test_ape_generation_left_padding_and_sliding_window():
    """APE: a left-padded batch decodes like each prompt alone, and past block_size the window
    slides as optimus_eval.py (APE_CL) generate(): re-read the last block_size tokens, positions 0.."""
    m = randomise(TinyTracer(TinyTracerConfig(vocab_size=30, n_layer=2, n_head=2, n_embd=16,
                                              block_size=12, position="ape"))).eval()
    g = torch.Generator().manual_seed(0)
    prompts = [torch.randint(1, 30, (n,), generator=g) for n in (3, 7)]
    batch = m.generate_greedy(prompts, 4)                      # 7 + 4 <= 12: KV-cached path
    for p, out in zip(prompts, batch):
        assert torch.equal(out, m.generate_greedy([p], 4)[0])

    def reference(p, n):                                       # the original loop, one row
        seq = p.clone()
        for _ in range(n):
            with torch.no_grad():
                logits = m(seq[-12:].unsqueeze(0)).logits
            seq = torch.cat([seq, logits[0, -1].argmax().view(1)])
        return seq
    long = m.generate_greedy(prompts, 15)                      # past 12: sliding path
    for p, out in zip(prompts, long):
        assert torch.equal(out, reference(p, 15))
    assert torch.equal(m._generate_sliding(prompts, 4)[1], batch[1])

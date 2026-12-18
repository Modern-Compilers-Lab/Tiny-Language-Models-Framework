"""Tests for codelab.interp: edits, positions, readouts, methods, and equivalence gates.

Tiny random models of two families (TinyTracer and a GQA Llama, plus GPT-BigCode / GPT-NeoX
where a check is family-specific) on CPU. The gates (G-I2/G-I3) run the ORIGINAL scripts'
functions on a tiny random model and compare with ours on the same weights and inputs:
  Aziz 05_xai copy_score.score_prefixes, force_heads.predict, ablate_heads.forward_last_ablated,
  build_copy_probes.earlier_delims          imported (their GPT class, ported weights)
  tiny_scale/repro interp.head_scores / dla_margins, crossmed.Comp, crossattn.Attn  imported
  ablation_stats.sample_heads               imported
  aziz_t1t2/followup_t2_trace_interventions.py main()               run on CPU (--no-amp)
  ablation_engine.py copy score / mean / force, r2_attnx_q.py attention exchange
                                            formulas copied (scripts need GPUs, corpora, Slurm)
A gate whose original file is absent is skipped.
"""
import copy
import importlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from codelab import interp, models
from codelab.data import names, tinypy
from codelab.data.tokenizers import tinypy as tinypy_tok
from codelab.interp import (Add, Capture, KeepOnly, Mean, Patch, Resample, Scale, SetPattern,
                            Zero, record, run)
from codelab.interp.methods import (ablation, attribution, copy_score, forced_attention,
                                    make_probes, patching)
from codelab.models.tinytracer import TinyTracer, TinyTracerConfig, load_legacy_checkpoint

REPO = Path(__file__).resolve().parents[2]                     # tlmf/
AGENT = REPO.parent                                            # agent_researcher/
AZIZ = REPO / "release_2026/dry_framework_new/05_xai"
REPRO = AGENT / "tiny_scale/repro"
STARCODER = AGENT / "codelab/experiments/starcoder_paper_experiments"
TOL = 2e-5


@pytest.fixture(autouse=True, scope="module")
def few_threads():
    """Tiny models: extra threads only add overhead (and shared nodes are busy)."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


# ---------------------------------------------------------------------------------------------
# tiny models and data
# ---------------------------------------------------------------------------------------------
def randomise(model, seed=0, scale=0.3):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, p in model.named_parameters():
            p.copy_(torch.randn(p.shape, generator=g) * scale)
    return model.eval()


def tiny(kind, vocab=52, seed=0):
    from transformers import AutoModelForCausalLM, GPTBigCodeConfig, GPTNeoXConfig, LlamaConfig
    torch.manual_seed(seed)
    if kind == "tinytracer":
        return randomise(TinyTracer(TinyTracerConfig(vocab_size=vocab, n_layer=2, n_head=4,
                                                     n_embd=32, block_size=512)), seed)
    common = dict(vocab_size=vocab, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                  intermediate_size=48, max_position_embeddings=512)
    cfg = {"llama": lambda: LlamaConfig(**common, num_key_value_heads=2),
           "gpt_neox": lambda: GPTNeoXConfig(**common, rotary_pct=0.25),
           "gpt_bigcode": lambda: GPTBigCodeConfig(vocab_size=vocab, n_embd=32, n_layer=2,
                                                   n_head=4, n_positions=512, multi_query=True)
           }[kind]()
    cfg._attn_implementation = "eager"
    m = AutoModelForCausalLM.from_config(cfg)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("bias") or "norm" in name or "ln" in name:
                p.add_(torch.randn_like(p) * 0.1)
    return m.eval()


FAMILIES = ["tinytracer", "llama"]
IDS = torch.randint(0, 52, (2, 13), generator=torch.Generator().manual_seed(3))


@pytest.fixture(params=FAMILIES)
def model(request):
    return tiny(request.param)


@pytest.fixture(scope="module")
def records():
    return tinypy.generate("alpha", n=16, seed=1, names=names.coverage(0.5, seed=0),
                           max_length=400)


def close(a, b, tol=TOL):
    return (a - b).abs().max().item() <= tol


# ---------------------------------------------------------------------------------------------
# edits do what they say
# ---------------------------------------------------------------------------------------------
def test_zero_sets_point_to_zero_only_at_positions(model):
    pt = "L1.attn.head2.output"
    clean = record(model, IDS, [pt])[pt]
    assert record(model, IDS, [pt], edits=[Zero(pt)])[pt].abs().max() == 0
    part = record(model, IDS, [pt], edits=[Zero(pt, positions=[2, 5])])[pt]
    assert part[:, [2, 5]].abs().max() == 0
    keep = [t for t in range(IDS.shape[1]) if t not in (2, 5)]
    assert close(part[:, keep], clean[:, keep])
    rows = record(model, IDS, [pt], edits=[Zero(pt, positions=[[1], [4, 6]])])[pt]
    assert rows[0, 1].abs().max() == 0 and rows[1, 4:7:2].abs().max() == 0
    assert close(rows[0, 4], clean[0, 4])


def test_patch_from_same_input_and_identical_model_is_a_no_op(model):
    base = run(model, IDS)
    twin = copy.deepcopy(model)
    for pt in ["L0.attn.head1.output", "L1.attn.head3.value", "L1.attn.head0.pattern",
               "L1.mlp.out", "L0.resid_post", "L1.resid_pre"]:
        assert close(run(model, IDS, edits=[Patch.from_run(model, IDS, pt)]), base)
        assert close(run(model, IDS, edits=[Patch.from_run(twin, IDS, pt)]), base)
    edits = interp.patches_from_run(twin, IDS, [f"L1.attn.head{h}.output" for h in range(4)])
    assert close(run(model, IDS, edits=edits), base)


def test_patch_from_other_input_changes_only_downstream(model):
    other = torch.randint(0, 52, IDS.shape, generator=torch.Generator().manual_seed(9))
    pt = "L1.resid_pre"
    donor = record(model, other, [pt])[pt]
    got = record(model, IDS, [pt, "L1.resid_post"], edits=[Patch(pt, donor, positions=[4])])
    clean = record(model, IDS, [pt])[pt]
    assert close(got[pt][:, 4], donor[:, 4]) and close(got[pt][:, :4], clean[:, :4])


def test_set_pattern_own_pattern_is_a_no_op_and_output_follows_pattern(model):
    base = run(model, IDS)
    pat = "L1.attn.head1.pattern"
    own = record(model, IDS, [pat])[pat]
    assert close(run(model, IDS, edits=[SetPattern(pat, own)]), base)
    assert close(run(model, IDS, edits=[SetPattern(pat, own[:, 7], positions=[7])]), base)
    # forcing onto keys: new row is uniform on them and the head output is pattern @ value
    pts = [pat, "L1.attn.head1.value", "L1.attn.head1.output"]
    e = SetPattern(pat, keys=[[1, 3], [2]], positions=[[9], [9]])
    acts = record(model, IDS, pts, edits=[e])
    p = acts[pat]
    assert torch.allclose(p[0, 9, [1, 3]], torch.tensor([0.5, 0.5])) and p[0, 9].sum() == 1
    assert p[1, 9, 2] == 1 and close(p[:, 8], own[:, 8])
    assert close(acts["L1.attn.head1.output"], p @ acts["L1.attn.head1.value"], 1e-5)
    assert not close(run(model, IDS, edits=[e]), base, 1e-4)
    # weight mixes and still sums to one
    half = record(model, IDS, [pat], edits=[SetPattern(pat, [0], 0.5, positions=[9])])[pat]
    assert close(half[:, 9], 0.5 * own[:, 9] + 0.5 * torch.eye(13)[0])


def test_keep_only_scale_add_resample_mean_capture(model):
    base = run(model, IDS)
    pt = "L0.attn.head0.output"
    assert close(run(model, IDS, edits=[KeepOnly(pt, positions=list(range(13)))]), base)
    kept = record(model, IDS, [pt], edits=[KeepOnly(pt, positions=[3])])[pt]
    assert kept[:, :3].abs().max() == 0 and kept[:, 3].abs().max() > 0
    assert interp.keep_only_heads(model, interp.all_heads(model)) == []
    some = interp.keep_only_heads(model, [(0, 1), (1, 2)])
    zero_rest = [Zero(f"L{l}.attn.head{h}.output") for l, h in interp.all_heads(model)
                 if (l, h) not in [(0, 1), (1, 2)]]
    assert close(run(model, IDS, edits=some), run(model, IDS, edits=zero_rest))
    assert close(run(model, IDS, edits=[Scale(pt, 1.0)]), base)
    assert close(run(model, IDS, edits=[Scale(pt, 0.0)]), run(model, IDS, edits=[Zero(pt)]))
    r = "L1.resid_post"
    v = torch.randn(32)
    clean = record(model, IDS, [r])[r]
    assert close(record(model, IDS, [r], edits=[Add(r, v, positions=[2])])[r][:, 2],
                 clean[:, 2] + v)
    assert close(run(model, IDS, edits=[Resample.from_run(model, IDS, "L1.mlp.out")]), base)
    assert close(run(model, IDS, edits=[Resample("L1.mlp.out", torch.zeros(2, 13, 32),
                                                 position_map=[-1] * 13)]), base)
    shifted = Resample.from_run(model, IDS, r, position_map=[0] + list(range(12)))
    assert close(record(model, IDS, [r], edits=[shifted])[r][:, 1:], clean[:, :-1])
    mu = interp.mean_activation(model, [IDS, IDS[:1]], pt)
    a = record(model, IDS, [pt])[pt]
    expect = (a.sum((0, 1)) + a[0].sum(0)) / (2 * 13 + 13)
    assert close(mu, expect, 1e-5)
    assert close(record(model, IDS, [pt], edits=[Mean(pt, model=model, reference=IDS)])[pt],
                 a.mean((0, 1)).expand_as(a), 1e-5)
    cap = Capture("L1.attn.head2.pattern", lambda p: p[:, -1])
    assert close(run(model, IDS, edits=[cap]), base)
    assert close(cap.values[0], record(model, IDS, ["L1.attn.head2.pattern"])
                 ["L1.attn.head2.pattern"][:, -1])


# ---------------------------------------------------------------------------------------------
# readouts
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["tinytracer", "llama", "gpt_neox", "gpt_bigcode"])
def test_logit_attribution_sums_to_the_logit(kind):
    m = tiny(kind)
    pos, correct, against = [5, 11], torch.tensor([3, 7]), torch.tensor([9, 1])
    for ag in (None, against):
        dla = interp.logit_attribution(m, IDS, pos, correct, ag)
        total = sum(v for k, v in dla.items() if k != "logit")
        assert (total - dla["logit"]).abs().max() < 1e-4
        assert len([k for k in dla if ".head" in k]) == 8
    logits = run(m, IDS)
    assert close(dla["logit"], interp.logit_diff(logits, pos, correct, against), 1e-5)
    by_layer = interp.logit_attribution(m, IDS, pos, correct, by_head=False)
    heads0 = sum(v for k, v in interp.logit_attribution(m, IDS, pos, correct).items()
                 if k.startswith("L0.head"))
    assert close(by_layer["L0.attn"], heads0, 1e-4)


def test_logit_lens_attention_to_logit_diff(model):
    L, _ = interp.head_counts(model)
    acts = record(model, IDS, [f"L{L - 1}.resid_post", "L1.attn.head0.pattern"])
    assert close(interp.logit_lens(model, acts[f"L{L - 1}.resid_post"]), run(model, IDS), 1e-4)
    p = acts["L1.attn.head0.pattern"]
    got = interp.attention_to(p, [6, 8], [[1, 2], [0]])
    assert close(got, torch.stack([p[0, 6, 1] + p[0, 6, 2], p[1, 8, 0]]))
    lg = run(model, IDS)
    best_other = interp.logit_diff(lg, 4, torch.tensor([lg[0, 4].argmax(), lg[1, 4].argmax()]))
    assert (best_other >= 0).all()


def test_linear_probe_separates_and_generalises():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(400, 16, generator=g)
    y = (X[:, 0] + 0.5 * X[:, 3] > 0).long()
    p = interp.fit_linear_probe(X, y, seed=1)
    assert p.train_accuracy > 0.95 and p.test_accuracy > 0.9
    assert (p.predict(X) == y).float().mean() > 0.9


# ---------------------------------------------------------------------------------------------
# positions
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("version", [1, 2])
def test_positions_round_trip_on_tinypy(records, version):
    tok = tinypy_tok(version)
    hf = tok.to_hf()
    for rec in records:
        t = interp.tokenize(rec, tok, end="\n\n")
        assert t.text == tinypy.to_text(rec, "trace") and t.ids == tok.encode(t.text)
        enc = hf(t.text, return_offsets_mapping=True)
        assert enc["input_ids"] == t.ids
        hft = interp.tokenize(rec, hf, end="\n\n")
        assert hft.ids == t.ids
        spans = interp.token_spans(t, "variable")
        assert len(spans) == len(rec.spans_of("variable")) + len(rec.spans_of("variable", True))
        for s in spans:
            assert "".join(tok.vocab[t.ids[i]] for i in s.tokens) == s.name
            assert [interp.token_spans(hft, "variable")[j].tokens for j in [spans.index(s)]][0] \
                == s.tokens
        first = interp.positions(t, "variable", id=0)
        assert first == [s.first for s in spans if s.id == 0]
        assert interp.positions(t, "variable", at="before") == [s.first - 1 for s in spans
                                                                 if s.first > 0]
        assert interp.positions(t, "variable", in_target=False, at="all") == \
            [i for s in spans if not s.in_target for i in s.tokens]


def _bpe(texts):
    from tokenizers import Tokenizer, decoders, models as tm, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    core = Tokenizer(tm.BPE())
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    core.decoder = decoders.ByteLevel()
    core.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=300, show_progress=False,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return PreTrainedTokenizerFast(tokenizer_object=core)


CODE = ["def add(a, b):\n    total = a + b\n    return total\n",
        "def scale(values, factor):\n    out = []\n    for v in values:\n"
        "        out.append(v * factor)\n    return out\n",
        "def first(items):\n    for item in items:\n        if item:\n            return item\n"
        "    return None\n"]


def test_positions_and_pairs_on_python_with_bpe():
    from codelab.data.transforms import python_record, rename
    tok = _bpe(CODE * 5)
    for code in CODE:
        rec = python_record(code)
        t = interp.tokenize(rec, tok)
        assert tok.decode(t.ids) == code
        for s in interp.token_spans(t, "variable"):
            covered = "".join(t.text[a:b] for a, b in (t.offsets[i] for i in s.tokens))
            assert s.name in covered and covered.strip() == s.name.strip() or \
                covered.strip().endswith(s.name)
        new = rename(rec, names.coverage(0.5, seed=1))
        p = interp.pair(rec, new, tok)
        assert len(p.matches) == len(rec.spans_of("variable"))
        for sa, sb in p.matches:
            assert (sa.id, sa.occurrence) == (sb.id, sb.occurrence)
            assert sa.name == p.a.text[sa.start:sa.end] and sb.name == p.b.text[sb.start:sb.end]
        m = interp.position_map(p.a, p.b)
        names_a = {i for sa, _ in p.matches for i in sa.tokens}
        for i, j in enumerate(m):
            if i not in names_a and j >= 0:
                assert p.a.ids[i] == p.b.ids[j]
        probes = interp.name_start_probes(t, group=0)
        for pr in probes:
            assert pr.answer == t.ids[pr.query + 1] and all(k < pr.query for k in pr.keys)


def test_probe_builders_and_split(records):
    tok = tinypy_tok(2)
    eq = tok.ids["="]
    probes = make_probes(records, tok, "boundary")
    assert probes and all(p.answer == eq and p.ids[p.query + 1] == eq for p in probes)
    for p in probes:
        name = p.meta["name"]
        L = len(tok.tokenize(name))
        assert "".join(tok.vocab[i] for i in p.ids[p.query - L + 1:p.query + 1]) == name
        for k in p.keys:      # the token after an earlier occurrence of the same name
            assert "".join(tok.vocab[i] for i in p.ids[k - L:k]) == name and k < p.query
    a, b = interp.split_by_group(probes, seed=0)
    uniq = np.array(sorted({p.group for p in probes}))
    perm = np.random.default_rng(0).permutation(len(uniq))
    sel = set(uniq[perm[:len(uniq) // 2]].tolist())
    assert {p.group for p in a} == sel and not sel & {p.group for p in b}
    assert len(a) + len(b) == len(probes)


# ---------------------------------------------------------------------------------------------
# methods (smoke + internal consistency) and one-call entry points
# ---------------------------------------------------------------------------------------------
def test_methods_end_to_end(records, tmp_path):
    m = tiny("tinytracer")
    tok = tinypy_tok(2)
    probes = make_probes(records, tok, "boundary")
    table = copy_score.copy_score(m, probes, views={"same": probes})
    assert len(table) == 8 and table.score_A.is_monotonic_decreasing
    assert np.allclose(table.score_B, table.score_B_same)
    scores = copy_score.copy_scores(m, probes)
    p0 = probes[0]
    ids = torch.tensor([p0.ids[:p0.query + 1]])
    pat = record(m, ids, ["L1.attn.head3.pattern"])["L1.attn.head3.pattern"]
    assert abs(scores[0, 1, 3] - float(pat[0, p0.query, p0.keys].sum())) < 1e-5

    ranking = list(zip(table.layer, table["head"]))
    _, part_b = interp.split_by_group(probes)
    metric = lambda e: interp.probe_accuracy(m, part_b, e)
    curve = ablation.ablation_curve(metric, ranking, ks=[1, 2], n_random=2)
    assert set(curve.condition) == {"none", "top", "unmatched", "layer_matched"}
    assert len(curve) == 1 + 2 * (1 + 2 + 2)
    mean_curve = ablation.ablation_curve(metric, ranking, ks=[1], n_random=1, controls=(),
                                         make_edits=ablation.mean_heads(m, ids))
    assert len(mean_curve) == 2

    summary, per_probe = forced_attention.forced_attention(m, part_b, ranking, ks=[1, 2],
                                                           n_random=2)
    assert summary.selfcheck_max_logit_diff.max() < 1e-4
    assert set(summary.condition) == {"copy_this", "copy_other", "random_this"}
    row = summary[(summary.condition == "copy_this") & (summary.k == 2)].iloc[0]
    assert row.n_fail + row.n_ok == len(part_b)
    assert row.n_repaired == int(((per_probe.base != per_probe.answer) &
                                  (per_probe.copy_this_k2 == per_probe.answer)).sum())

    att = attribution.attribution_table(m, part_b[:6], against=[tok.ids[c] for c in "abcxyz"])
    assert abs(att.set_index("component").loc["residual", "mean"]) < 1e-4

    # one-call entry points from a saved model folder
    m.save_pretrained(tmp_path / "tt")
    t2 = copy_score.run_copy_score(str(tmp_path / "tt"), records, tok)
    assert np.allclose(t2.score_A, table.score_A, atol=1e-6)
    assert len(attribution.run_attribution(str(tmp_path / "tt"), records[:3], tok))


def test_patching_methods(model):
    other = torch.randint(0, 52, IDS.shape, generator=torch.Generator().manual_seed(9))
    metric = lambda lg: float(lg[:, -1].log_softmax(-1)[:, 5].mean())
    twin = copy.deepcopy(model)
    comps = patching.head_components(model)
    same = patching.patch_effects(model, twin, IDS, IDS, comps, metric)
    assert np.allclose(same.metric, same.recipient, atol=1e-5)
    # patching every component of layer 1 from the clean run gives the clean metric
    L1 = {"all": [f"L1.attn.head{h}.output" for h in range(4)] + ["L1.mlp.out"],
          "resid": ["L1.resid_post"]}
    eff = patching.patch_effects(model, model, other, IDS, L1, metric).set_index("component")
    assert abs(eff.loc["resid", "recovered"] - 1) < 1e-4
    # path patching through the full input of the next layer == activation patching
    sender = "L0.attn.head2.output"
    act = patching.patch_effects(model, model, other, IDS, {"s": [sender]}, metric)
    path = patching.path_patching(model, IDS, other, [sender], ["L1.resid_pre"], metric)
    assert abs(act.metric[0] - path.metric[0]) < 1e-5
    none = patching.path_patching(model, IDS, other, ["L1.attn.head0.output"],
                                  ["L1.attn.head1.query"], metric)
    assert abs(none.metric[0] - none.corrupted[0]) < 1e-5


# ---------------------------------------------------------------------------------------------
# equivalence gates against the original scripts
# ---------------------------------------------------------------------------------------------
CLASH = ("tinypy_tokenizer", "model", "interp", "copy_score", "ablate_heads",
         "cumulative_ablation", "force_heads", "build_copy_probes", "crossmed", "crossattn",
         "ablation_stats", "eval_harness", "followup_t2_trace_interventions")


def import_original(directory, name):
    """Import a module of an original script folder without letting its generic module names
    (model, interp, tinypy_tokenizer...) clash with each other's or ours."""
    if not (Path(directory) / f"{name}.py").exists():
        pytest.skip(f"{directory}/{name}.py not present")
    saved = {k: sys.modules.pop(k) for k in CLASH if k in sys.modules}
    sys.path.insert(0, str(directory))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(directory))
        for k in CLASH:
            sys.modules.pop(k, None)
        sys.modules.update(saved)


def port(original, tmp_path, n_head):
    f = tmp_path / "ckpt.pth"
    torch.save(original.state_dict(), f)
    return load_legacy_checkpoint(f, n_head=n_head)


@pytest.fixture(scope="module")
def aziz():
    cs = import_original(AZIZ, "copy_score")
    sys.modules["copy_score"] = cs              # force_heads imports these by name
    try:
        ab = import_original(AZIZ, "ablate_heads")
        sys.modules["ablate_heads"] = ab
        cu = import_original(AZIZ, "cumulative_ablation")
        sys.modules["cumulative_ablation"] = cu
        fh = import_original(AZIZ, "force_heads")
        bp = import_original(AZIZ, "build_copy_probes")
    finally:
        for k in ("copy_score", "ablate_heads", "cumulative_ablation"):
            sys.modules.pop(k, None)
    return cs, ab, fh, bp


def test_gate_aziz_copy_force_ablate(aziz, records, tmp_path):
    """G-I2/G-I3: copy scores, forced logits (3 conditions + self-check) and zero-ablation
    logits equal Aziz's 05_xai functions on the same tiny model and probes."""
    cs, ab, fh, bp = aziz
    torch.manual_seed(0)
    orig = randomise(cs.GPT(52, n_embd=32, n_head=4, n_layer=2), seed=4)
    ours = port(orig, tmp_path, n_head=4)
    tok = tinypy_tok(2)
    probes = make_probes(records, tok, "boundary")
    assert len(probes) > 20 and sum(bool(p.other_keys) for p in probes) > 10
    # probe keys == build_copy_probes.earlier_delims on the token strings
    for p in probes:
        toks = [tok.vocab[i] for i in p.ids]
        name = toks[p.meta["name_start"]:p.query + 1]
        assert bp.earlier_delims(toks, p.meta["name_start"], name) == p.keys
        assert fh.other_targets(toks, p.meta["name_start"], p.meta["name"]) == p.other_keys
    prefixes = [p.ids[:p.query + 1] for p in probes]
    cs.EQ_ID = tok.ids["="]
    theirs, pred, _, _ = cs.score_prefixes(orig, prefixes, [p.keys for p in probes], "cpu",
                                           8, 512)
    mine = copy_score.copy_scores(ours, probes, batch_size=5)
    assert np.abs(theirs - mine).max() < 1e-5
    base = interp.probe_logits(ours, probes)
    assert (base.argmax(-1).numpy() == pred).all()

    items = [{"ids": p.ids[:p.query + 1], "this": p.keys, "other": p.other_keys} for p in probes]
    heads = [(1, 2), (0, 3)]
    for key, attr in (("this", "keys"), ("other", "other_keys")):
        ref = fh.predict(orig, items, key, heads, "cpu", 8)
        got = interp.probe_logits(ours, probes, forced_attention.force_edits(heads, attr))
        has = np.array([bool(it[key]) for it in items])
        assert np.abs(ref[has] - got.numpy()[has]).max() < 1e-4
    ref = fh.predict(orig, items, "this", heads, "cpu", 8, self_check=True)
    assert np.abs(ref - base.numpy()).max() < 1e-4
    # zero ablation
    inp = torch.tensor([prefixes[0]])
    ref = ab.forward_last_ablated(orig, inp, torch.ones_like(inp).float(), ab.as_ablate_dict(heads))
    got = run(ours, inp, edits=ablation.zero_heads(heads))[:, -1]
    assert close(ref, got, 1e-4)
    acc = ab.acc_eq(orig, prefixes, "cpu", 8, 512, heads, tok.ids["="])
    mine_acc = interp.probe_accuracy(ours, probes, ablation.zero_heads(heads))
    assert abs(acc - mine_acc) < 1e-9


@pytest.fixture(scope="module")
def repro():
    I = import_original(REPRO, "interp")
    sys.modules["interp"] = I
    try:
        X = import_original(REPRO, "crossmed")
        sys.modules["crossmed"] = X
        A = import_original(REPRO, "crossattn")
    finally:
        sys.modules.pop("interp", None)
        sys.modules.pop("crossmed", None)
    return I, X, A


def repro_gpt(I, seed):
    torch.manual_seed(seed)
    return randomise(I.GPT(52, n_layer=2, n_head=4, n_embd=32), seed)


def test_gate_repro_head_scores_and_dla(repro, records, tmp_path):
    """G-I2: tiny_scale/repro/interp.py head_scores (copy-head selection of cmd_analyze) and
    dla_margins equal our copy_scores mean and attribution_table."""
    I, _, _ = repro
    orig = repro_gpt(I, 5)
    ours = port(orig, tmp_path, n_head=4)
    tok = tinypy_tok(1)                                        # repro's tokenizer (original)
    texts = [tinypy.to_text(r)[:-2] for r in records]
    sc, n = I.head_scores(orig, texts, "cpu")
    probes = make_probes(records, tok, "boundary", in_target=True)
    assert n == len(probes)
    assert np.abs(sc - copy_score.copy_scores(ours, probes).mean(0)).max() < 1e-5

    d = I.dla_margins(orig, texts[:6], "cpu")["unknown"]
    sub = [p for p in probes if p.group < 6]
    letters = [tok.ids[c] for c in "abcdefghijklmnopqrstuvwxyz"]
    table = attribution.attribution_table(ours, sub, against=letters).set_index("component")
    rename = {"emb": "embed", "total": "logit", "bias": "bias"}
    for key, values in d.items():
        mine = rename.get(key) or (key.replace("MLP", ".mlp") if key.endswith("MLP")
                                   else key.replace("H", ".head"))
        assert abs(np.mean(values) - table.loc[mine, "mean"]) < 1e-4, key


def test_gate_crossmed_crossattn_exchange(repro, tmp_path):
    """G-I3: paired-model exchange of head outputs / MLPs (crossmed.Comp) and of patterns /
    values / both (crossattn.Attn) equal our Patch edits between the two ported models."""
    I, X, A = repro
    oD, oC = repro_gpt(I, 1), repro_gpt(I, 2)
    (tmp_path / "d").mkdir(), (tmp_path / "c").mkdir()
    mD, mC = port(oD, tmp_path / "d", 4), port(oC, tmp_path / "c", 4)
    inp = torch.randint(0, 52, (2, 17), generator=torch.Generator().manual_seed(1))
    cD, cC = X.Comp(oD), X.Comp(oC)
    cD.cap_h, cD.cap_m = {}, {}
    with torch.no_grad():
        oD(inp)
    don = (cD.cap_h, cD.cap_m)
    cD.cap_h = cD.cap_m = None
    for comps, points in (([("h", 1, 2)], ["L1.attn.head2.output"]),
                          ([("m", 0)], ["L0.mlp.out"]),
                          ([("h", 0, 1), ("h", 1, 3), ("m", 1)],
                           ["L0.attn.head1.output", "L1.attn.head3.output", "L1.mlp.out"])):
        cC.set(comps, *don)
        with torch.no_grad():
            ref, _ = oC(inp)
        cC.clear()
        got = run(mC, inp, edits=interp.patches_from_run(mD, inp, points))
        assert close(ref, got, 1e-4)
    for h in cD.hd + cC.hd:
        h.remove()
    aD, aC = A.Attn(oD), A.Attn(oC)
    aD.cap = {}
    with torch.no_grad():
        oD(inp)
    cap, aD.cap = aD.cap, None
    heads = [("h", 0, 2), ("h", 1, 1)]
    parts = {"pattern": ["pattern"], "value": ["value"], "both": ["pattern", "value"]}
    for mode, ps in parts.items():
        aC.set(heads, mode, cap)
        with torch.no_grad():
            ref, _ = oC(inp)
        aC.clear()
        pts = [f"L{l}.attn.head{h}.{p}" for _, l, h in heads for p in ps]
        got = run(mC, inp, edits=interp.patches_from_run(mD, inp, pts))
        assert close(ref, got, 1e-4), mode


def test_gate_r2_attnx_value_exchange_gqa(monkeypatch):
    """G-I3: the 158M analyses' per-query-head pattern / value exchange under GQA and the positional
    residual exchange (supp_code/pretrained/code/r2_attnx_q.py), formula copied from its
    `attn` (lines 70-91) and `blk_pre_kw` (line 100), equal our Patch on head{h}.pattern /
    head{h}.value / L{l}.resid_pre with positions."""
    import transformers.models.llama.modeling_llama as MQ
    rec, don = tiny("llama", seed=0), tiny("llama", seed=1)
    randomise(don, seed=7, scale=0.2)
    randomise(rec, seed=8, scale=0.2)
    inp = torch.randint(0, 52, (2, 15), generator=torch.Generator().manual_seed(2))
    ST, cache = {"mode": "none"}, {}

    def attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        # copied from r2_attnx_q.py `attn`
        l = module.layer_idx
        ks = MQ.repeat_kv(key, module.num_key_value_groups)
        vs = MQ.repeat_kv(value, module.num_key_value_groups)
        w = torch.matmul(query, ks.transpose(2, 3)) * scaling
        if attention_mask is not None:
            w = w + attention_mask
        w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
        if ST["mode"] == "capture":
            cache[("p", l)] = w.detach(); cache[("v", l)] = vs.detach()
        elif ST["mode"] == "ax" and l in ST["heads"]:
            hk = ST["heads"][l]
            w = w.clone(); vs = vs.clone()
            if ST["axm"] in ("pat", "both"):
                w[:, hk] = cache[("p", l)][:, hk]
            if ST["axm"] in ("val", "both"):
                vs[:, hk] = cache[("v", l)][:, hk]
        return torch.matmul(w, vs).transpose(1, 2).contiguous(), w
    monkeypatch.setattr(MQ, "eager_attention_forward", attn)
    with torch.no_grad():
        ST["mode"] = "capture"; don(input_ids=inp)
        assert cache, "the eager attention override was not used"
        heads = {1: [1, 2]}           # heads 1 and 2 are in different kv groups (G=2)
        for axm, ps in (("pat", ["pattern"]), ("val", ["value"]), ("both", ["pattern", "value"])):
            ST.update(mode="ax", heads=heads, axm=axm)
            ref = rec(input_ids=inp).logits
            ST["mode"] = "none"
            pts = [f"L1.attn.head{h}.{p}" for h in heads[1] for p in ps]
            got = run(rec, inp, edits=interp.patches_from_run(don, inp, pts))
            assert close(ref, got, 1e-4), axm
        # residual exchange at the input of layer 1, NAME positions only (kind "res")
        mask = torch.zeros(2, 15, 1); mask[0, 3] = mask[1, 7:9] = 1
        x_don = record(don, inp, ["L1.resid_pre"])["L1.resid_pre"]

        def pre(mod, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            x2 = x + mask * (x_don - x)                        # r2_attnx_q.py line 100
            if args:
                return (x2,) + tuple(args[1:]), kwargs
            return args, dict(kwargs, hidden_states=x2)
        h = rec.model.layers[1].register_forward_pre_hook(pre, with_kwargs=True)
        ref = rec(input_ids=inp).logits
        h.remove()
    got = run(rec, inp, edits=[Patch("L1.resid_pre", x_don, positions=mask[..., 0].bool())])
    assert close(ref, got, 1e-4)


def test_gate_ablation_engine_formulas(records):
    """G-I2/G-I3 for the StarCoder engine ablation_engine.py (not importable: needs the corpus, Slurm, its runtime).
    Formulas copied from codelab/experiments/starcoder_paper_experiments/ablation_engine.py:
      copy score  Engine.ranking_means, lines 150-153: A[bi,:,:,q,targets].sum(-1), q = cover[0]-1,
                  targets = first tokens of earlier occurrences of the same variable (Data.targets)
      mean        hook mode 'mean' (lines 107-115): head slice of the c_proj input replaced by its
                  mean over all real tokens of the reference batches
      force       hook mode 'force' (lines 116-127): full_weights @ values at (b, q) for the heads
    on a tiny GPT-BigCode (multi-query) with eager attention."""
    m = tiny("gpt_bigcode")
    tok = tinypy_tok(2)
    probes = make_probes(records[:6], tok, "name_start")
    mine = copy_score.copy_scores(m, probes)
    for i, p in enumerate(probes[:20]):
        with torch.no_grad():
            out = m.transformer(input_ids=torch.tensor([p.ids]), output_attentions=True)
        A = torch.stack(out.attentions, 1).float()
        ref = A[0, :, :, p.query, p.keys].sum(-1).numpy()
        assert np.abs(ref - mine[i]).max() < 1e-5
    # mean ablation through a pre-hook on c_proj, as the engine
    D, H = m.config.n_embd // m.config.n_head, m.config.n_head
    ref_ids = torch.randint(0, 52, (3, 11), generator=torch.Generator().manual_seed(5))
    sums = {}
    hs = [m.transformer.h[l].attn.c_proj.register_forward_pre_hook(
        lambda mod, a, l=l: sums.__setitem__(l, sums.get(l, 0) + a[0].sum((0, 1)).double()))
        for l in range(2)]
    with torch.no_grad():
        m.transformer(input_ids=ref_ids)
    for h in hs:
        h.remove()
    means = {l: (sums[l] / ref_ids.numel()).float() for l in range(2)}
    heads = [(1, 2), (0, 0)]

    def mean_hook(l):
        def pre(mod, args):
            x = args[0].clone()
            for ll, hh in heads:
                if ll == l:
                    x[..., hh * D:(hh + 1) * D] = means[l][hh * D:(hh + 1) * D]
            return (x,)
        return pre
    hs = [m.transformer.h[l].attn.c_proj.register_forward_pre_hook(mean_hook(l)) for l in range(2)]
    with torch.no_grad():
        ref = m(input_ids=IDS).logits
    for h in hs:
        h.remove()
    edits = ablation.mean_heads(m, ref_ids)(heads)
    assert close(ref, run(m, IDS, edits=edits), 1e-4)
    # forced attention at one query per row
    p = probes[0]
    ids = torch.tensor([p.ids[:p.query + 1]])
    w = torch.zeros(ids.shape[1]); w[p.keys] = 1 / len(p.keys)
    with torch.no_grad():
        out = m.transformer(input_ids=ids, output_hidden_states=True)
    v_all = {}
    for l in range(2):
        x = m.transformer.h[l].ln_1(out.hidden_states[l])
        qkv = m.transformer.h[l].attn.c_attn(x)
        v_all[l] = qkv[..., -D:]                               # multi-query: one value head
    def force_hook(l):
        def pre(mod, args):
            x = args[0].clone()
            for ll, hh in heads:
                if ll == l:
                    x[0, p.query, hh * D:(hh + 1) * D] = w @ v_all[l][0]
            return (x,)
        return pre
    hs = [m.transformer.h[l].attn.c_proj.register_forward_pre_hook(force_hook(l)) for l in range(2)]
    with torch.no_grad():
        ref = m(input_ids=ids).logits[0, p.query]
    for h in hs:
        h.remove()
    got = interp.probe_logits(m, [p], forced_attention.force_edits(heads))[0]
    assert close(ref, got, 1e-4)


def test_gate_sample_heads_identical():
    """Our random_heads draws exactly what ablation_stats.sample_heads draws (all modes)."""
    rs = import_original(STARCODER, "ablation_stats")
    g = np.random.default_rng(3)
    ranking = [tuple(x) for x in g.permutation([(l, h) for l in range(6) for h in range(3)])]
    ranking = [(int(l), int(h)) for l, h in ranking]
    for mode in ("unmatched", "layer_matched", "same_layer_range"):
        for k in (1, 3, 5):
            ref = rs.sample_heads(ranking, k, mode, n=4)
            got = ablation.random_heads(ranking, k, mode, n=4)
            assert [[tuple(map(int, x)) for x in d] for d in ref[0]] == got[0]
            assert ref[1] == got[1]



# ---------------------------------------------------------------------------------------------
# T2: trace interventions (complete greedy traces under ablation / forced attention)
# ---------------------------------------------------------------------------------------------
AZIZ_T2 = AGENT / "exchange_in/aziz_t1t2"


@pytest.fixture(scope="module")
def aziz_t2():
    """Aziz's T2 script and eval_harness.EvalGPT, imported with their folders on the path."""
    dirs = [AZIZ, REPO / "release_2026/dry_framework_new/common", AZIZ_T2]
    if not all(d.exists() for d in dirs) or not (AZIZ_T2 / "followup_t2_trace_interventions.py").exists():
        pytest.skip("Aziz's T2 script or its dependencies are absent")
    saved = {k: sys.modules.pop(k) for k in CLASH if k in sys.modules}
    for d in dirs:
        sys.path.insert(0, str(d))
    try:
        t2 = importlib.import_module("followup_t2_trace_interventions")
        return t2, sys.modules["eval_harness"].EvalGPT
    finally:
        for d in dirs:
            sys.path.remove(str(d))
        for k in CLASH:
            sys.modules.pop(k, None)
        sys.modules.update(saved)


def test_trace_tracker_and_draws(aziz_t2):
    from codelab.interp.methods import trace_interventions as TI
    t2, _ = aziz_t2
    atok, tok = t2.TinypyTokenizer(), tinypy_tok(2)
    assert atok.keywords == tok.vocab                           # same ids
    prompt = "ab=3\nc=ab+1\nif c<ab:\n\tab=c\n#STEP\n"
    ref = tok.tokenize("@ab=3$\n#STEP\nab=3\n@c=ab+1$ab?3\n")
    a, b = t2.Track(tok.tokenize(prompt), ref), TI.NameTracker(tok.tokenize(prompt), ref)
    for t in ref[:12] + ["x", "="]:
        a.push_gen(t), b.push_generated(t)
        assert (a.occ, a.run_start, a.on_ref, a.force_targets()) == \
            (b.occ, b.run_start, b.on_ref, b.force_targets())
    for pct, seed in (("0.5", "2345"), ("1", "97346")):
        rng_a = np.random.default_rng(t2.crc_seed("t2", pct, seed))
        rng_b = np.random.default_rng(TI.crc_seed("t2", pct, seed))
        sel = [(9, 15), (9, 12), (9, 13)]
        assert t2.draw_random(3, 3, sel, 12, 16, rng_a) == TI.draw_random(3, 3, sel, 12, 16, rng_b)


def test_gate_trace_interventions_equal_aziz_t2(aziz_t2, tmp_path, monkeypatch):
    """Aziz's followup_t2 main() (CPU, --no-amp) and run_trace_interventions write identical
    CSVs for all seven conditions, on a tiny random model whose window (block_size 96) is
    exceeded. References: the model's own forced_match traces, so the oracle forces often."""
    import contextlib, io
    from codelab.interp.methods import trace_interventions as TI
    t2, EvalGPT = aziz_t2
    BS, pct, seed = 96, "0.5", "2345"
    g = torch.Generator().manual_seed(0)
    ev = EvalGPT(52, 32, 4, 2, BS).eval()
    with torch.no_grad():
        for p in ev.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    ckpt = tmp_path / f"train/run_stage1_pct{pct}_seed{seed}/checkpoints/shard023.pt"
    ckpt.parent.mkdir(parents=True)
    torch.save({"model": ev.state_dict(),
                "config": dict(vocab_size=52, n_embd=32, n_head=4, n_layer=2, block_size=BS)}, ckpt)
    pd.DataFrame([dict(model_pct=0.5, model_seed=2345, probe_seed=2345,
                       heads="L1H2 L1H0 L0H3 L0H1")]).to_csv(tmp_path / "copy.csv", index=False)
    model, tok = TI.load_checkpoint(ckpt), tinypy_tok(2)
    assert torch.equal(model.lm_head.weight, ev.lm_head.weight)

    # references: the model's own traces (plain, then forced on those), so that the oracle
    # finds traces that follow the reference and acts (cut where they would not read back)
    ds = tinypy.generate("alpha", n=6, seed=0, names=names.coverage(0.5, seed=0), max_length=250)
    data = tmp_path / "data"
    data.mkdir()
    path = data / "10240_snippets_test_OOD.txt"
    path.write_text("".join(tinypy.to_texts(ds, "trace")))
    for force in ([], [(1, 2), (1, 0), (0, 3)]):
        progs = TI.load_programs(path)
        G, _ = TI.generate_traces(model, progs, tok, force=force)
        texts = []
        for prog, ids in zip(progs, G):
            toks = [tok.vocab[i] for i in ids]
            text = "".join(toks).split("\n\n")[0]
            while text and tok.tokenize(text) != toks[:len(tok.tokenize(text))]:
                text = text[:-1]
            texts.append("".join(prog["prompt_toks"]) + text.rstrip("\n"))
        path.write_text("\n\n".join(texts) + "\n\n")
    progs = TI.load_programs(path)

    for cond, draw in [("none", None), ("forced_match", None), ("forced_on_error", None),
                       ("ablate_selected", None), ("ablate_random", 0), ("ablate_random", 1),
                       ("ablate_random", 2)]:
        argv = ["t2", "--pct", pct, "--seed", seed, "--condition", cond, "--train-dir",
                str(tmp_path / "train"), "--data-dir", str(data), "--copy-summary",
                str(tmp_path / "copy.csv"), "--start", "0", "--end", "100", "--batch-size", "4",
                "--out-dir", str(tmp_path / "aziz"), "--no-amp", "--device", "cpu"]
        monkeypatch.setattr(sys, "argv", argv + ([] if draw is None else ["--draw", str(draw)]))
        with contextlib.redirect_stdout(io.StringIO()):
            t2.main()
    table = TI.run_trace_interventions(ckpt, data / "10240_snippets_test_OOD.txt", pct=pct,
                                       seed=seed, copy_summary=tmp_path / "copy.csv", start=0,
                                       end=100, batch_size=4, out_dir=tmp_path / "ours")
    assert list(table.columns) == TI.COLUMNS and len(table) == 7 * len(progs)
    forced = {}
    for cond in TI.CONDITIONS:
        name = f"t2_pct{pct}_seed{seed}_{cond}.csv"
        a = pd.read_csv(tmp_path / "aziz" / name, keep_default_na=False)
        b = pd.read_csv(tmp_path / "ours" / name, keep_default_na=False)
        pd.testing.assert_frame_equal(a, b)
        forced[cond] = int(a.n_forced.sum())
    assert forced["forced_match"] > 0 and forced["forced_on_error"] > 0   # the oracle acted
    prompt_len = {p["idx"]: len(p["prompt_ids"]) for p in progs}
    assert (table.idx.map(prompt_len) + table.gen_len > BS).mean() > 0.5   # past the window


def test_window_generation_equals_eval_harness(aziz_t2, tmp_path):
    """greedy_generate(window=W) = eval_harness.generate with block_size W (KV truncation),
    on prompts shorter than W whose generation runs well past it."""
    import contextlib
    from codelab.evaluate.kinds import greedy_generate
    from codelab.interp.methods import trace_interventions as TI
    t2, EvalGPT = aziz_t2
    W = 16
    g = torch.Generator().manual_seed(1)
    ev = EvalGPT(52, 32, 4, 2, W).eval()
    with torch.no_grad():
        for p in ev.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    ckpt = tmp_path / "shard.pt"
    torch.save({"model": ev.state_dict(),
                "config": dict(vocab_size=52, n_embd=32, n_head=4, n_layer=2, block_size=W)}, ckpt)
    model = TI.load_checkpoint(ckpt)
    gen = EvalGPT.forward.__globals__["generate"]                  # eval_harness.generate
    prompts = [torch.randint(0, 52, (n,), generator=g).tolist() for n in (5, 9, 12)]
    theirs = gen(ev, [torch.tensor(p) for p in prompts], 30, eos_token_id=999, device="cpu",
                 ctx=contextlib.nullcontext(), block_size=W)
    assert greedy_generate(model, prompts, 30, window=W) == theirs

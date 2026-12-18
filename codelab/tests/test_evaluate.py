"""Tests for codelab.evaluate: the three task kinds, TinyPy tasks, real-code tasks, benchmarks.

Always run (CPU, tiny random models, no network):
  * Scores / retention / span_tokens / the scoring rules against verbatim copies of the originals;
  * trace_exact_match against the ORIGINAL simple_arch.py, run on a tiny random TinyTracer;
  * first_divergence / name_endings against tiny_scale/repro interp.score_tf and
    generality.end_decisions (skipped if tiny_scale/repro is absent);
  * edits: a no-op edit gives the same results through hooks.run;
  * benchmarks: three hand-written problems, a fake model, the sandbox timeout.
Gates (skip when the files are absent):
  * G-E1: CODELAB_TINYPY_CKPT (a legacy TinyTracer .pth, model_cfg.json next to it) and
    CODELAB_TINYPY_TEST (a test.txt): our trace_exact_match equals simple_arch.py on 200 programs.
  * G-E2 (marked slow): the 19M GPT-BigCode snapshot of small_scale_diversity_starcoder; our
    idrep / misuse localization / misuse detection / cloze / non-identifier numbers equal the
    October library's, computed in subprocesses by this file's __main__ (October runner).

    cd tlmf/codelab && python -m pytest -q tests/test_evaluate.py
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# ============================================================================ October runner
# Run as `python tests/test_evaluate.py october {decmech|varmisuse} MODEL_DIR OUT.json` with
# PYTHONHASHSEED=0 and the October core on PYTHONPATH. It builds a small item set with the
# October library, scores it with the October library's own functions, and writes items +
# numbers. Two kinds, two processes: importing varmisuse sets WHYSCALE_BLOCK=319 for the whole
# process (renaming/experiments/tasks.py explains why the paper ran them separately).
THREADS = int(os.environ.get("OMP_NUM_THREADS", 8))
SIZES = dict(idrep=80, vmloc_sources=120, vmloc_items=8, cloze=80, comp=24, misuse=24)


def _october_decmech(model_dir, out):
    import tempfile
    import torch
    from types import SimpleNamespace
    from unittest.mock import patch
    from codelab.legacy import library
    from codelab.tasks.paper import quiet_command
    DM = library("decmech")
    torch.set_num_threads(THREADS)
    name = os.path.basename(os.path.normpath(model_dir))
    tmp = tempfile.mktemp(suffix=".json", dir=".")

    def ns(**kw):
        return SimpleNamespace(model=model_dir, device="cpu", threads=THREADS, batch=16, max_len=320,
                               limit=0, write_smoke=True, out=tmp, **kw)
    res = {}
    # idrep: cmd_idcurve itself, on the first SIZES['idrep'] real6 functions
    a = ns(n=SIZES["idrep"])
    quiet_command(DM.cmd_idcurve)(a)
    cell = json.load(open(tmp))["idcurves"][name]["A_reproduction"]
    items, _ = DM.curve_views(a)
    res["idrep"] = {"items": [{"i": r["i"], "names": r["names"], "views": r["views"],
                               "occ": r["occ"]} for r in items],
                    "N0": cell["N0_accuracy"], "N4": cell["N4_accuracy"],
                    "N4_retention": cell["N4_retention"]}
    # vmloc: vmloc_items + vmloc_score (views 0 and 1; cmd_vmloc would score all five)
    tok, model = DM.load_lm(model_dir, DM.device_of("cpu"))
    recs, _ = DM.vmloc_items(DM.real6_sources(SIZES["vmloc_sources"]), tok,
                             cap=SIZES["vmloc_items"], max_len=320)
    hits = {n: DM.vmloc_score(model, tok, recs, n, DM.device_of("cpu"), 16, 320) for n in (0, 1)}
    res["vmloc"] = {"items": [{"src_index": r["src_index"], "cands": r["cands"], "k_bug": r["k_bug"],
                               "wrong": r["wrong"], "true": r["true"],
                               "sites": [{"k": s["k"], "id": s["id"], "ins": s["ins"]}
                                         for s in r["sites"]],
                               "views": {n: [r["views"][n][0], None, list(r["views"][n][2]), None]
                                         for n in (0, 1)}} for r in recs],
                    "loc": {n: h["mean"]["loc"].tolist() for n, h in hits.items()},
                    "joint": {n: h["mean"]["joint"].tolist() for n, h in hits.items()}}
    # cloze: cmd_cloze on an even-stride subset of the cached 3,000-sample item set
    all_items, meta = DM.cloze_items("all", 3000)
    sub = all_items[::max(1, len(all_items) // SIZES["cloze"])][:SIZES["cloze"]]
    with patch.object(DM, "cloze_items", return_value=(sub, meta)):
        quiet_command(DM.cmd_cloze)(ns(variant="all", n_sample=3000, per_item=False))
    cz = json.load(open(tmp))["cloze_all"][name]
    res["cloze"] = {"items": sub, "N0_accuracy_safe": cz["N0_accuracy_safe"],
                    "N1_retention_safe": cz["N1"]["retention_safe"]}
    # non-identifier control: cmd_comp (teacher-forced part)
    a = ns(n=SIZES["comp"], seed=564, gen_n=0, gen_batch=24, no_gen=True)
    quiet_command(DM.cmd_comp)(a)
    comp = json.load(open(tmp))["completion"][name]
    _, texts, occs, fn_ids, _, _ = DM.real6_occs(a)
    res["comp"] = {"texts": {v: {f: texts[v][f] for f in fn_ids} for v in ("identity", "samelen")},
                   "occs": {f: {v: occs[f][v] for v in ("identity", "samelen")} for f in fn_ids},
                   "identity": comp["identity"]["unpaired"]["nonident"],
                   "samelen": comp["samelen"]["unpaired"]["nonident"],
                   "retention": comp["samelen"]["paired_nonident"]["retention"]}
    os.remove(tmp)
    Path(out).write_text(json.dumps(res))


def _october_varmisuse(model_dir, out):
    import torch
    from codelab.legacy import library
    VM = library("varmisuse")                    # first: sets WHYSCALE_BLOCK=319
    torch.set_num_threads(THREADS)
    items, meta = VM.build_items(SIZES["misuse"])
    items = {"var": items["var"], "op": []}
    raw = VM.run_model(model_dir, items, "decoder", "cpu", 8, 8, amp=False)
    var = raw["var"]
    Path(out).write_text(json.dumps({
        "items": [{"i": it["i"], "good": {n: it["good"][n] for n in (0, 1)},
                   "bad": {n: it["bad"][n] for n in (0, 1)}} for it in items["var"]],
        "correct": {n: var[n]["correct"] for n in (0, 1)},
        "accuracy": float(sum(var[0]["correct"]) / len(var[0]["correct"]))}))


if __name__ == "__main__" and sys.argv[1:2] == ["october"]:
    kind, model_dir, out = sys.argv[2:5]
    (_october_decmech if kind == "decmech" else _october_varmisuse)(model_dir, out)
    sys.exit(0)


import pandas as pd
import pytest
import torch

from codelab.data import tinypy
from codelab.data.records import Dataset, Record, Span
from codelab.data.tokenizers import TinyPyTokenizer
from codelab.evaluate import benchmarks as B
from codelab.evaluate import code_tasks as C
from codelab.evaluate import kinds as K
from codelab.evaluate import tinypy_tasks as T
from codelab.models import Scale
from codelab.models.tinytracer import TinyTracer, TinyTracerConfig

REPO = Path(__file__).resolve().parents[2]                     # tlmf/
AGENT = REPO.parent                                            # agent_researcher/
SIMPLE_ARCH = REPO / "release_2026/research_question_2/evaluation/simple_arch.py"
REPRO = AGENT / "tiny_scale/repro"
OCTOBER_CORE = AGENT / "codelab/core"
SMALL = AGENT / "codelab/experiments/small_scale_diversity_starcoder"
SNAP = SMALL / "runs/starcoder/plain-s1337/snap100"
PAPER_CACHE = SMALL / "runs/paper-cache"
PY = sys.executable


# ============================================================================ fixtures
def tiny_tracer(seed=0, n_layer=2, n_head=4, n_embd=48):
    torch.manual_seed(seed)
    return TinyTracer(TinyTracerConfig(vocab_size=52, n_layer=n_layer, n_head=n_head,
                                       n_embd=n_embd)).eval()


def tinypy_test_set(n=12, seed=454647):
    """Generated programs, written and read back as a historical test.txt."""
    return tinypy.generate("alpha", n=n, seed=seed)


def write_test_file(ds, path):
    path.write_text("".join(tinypy.to_texts(ds, "trace")))
    return tinypy.read_trace_file(path)


# ============================================================================ kinds
def test_scores_and_retention_denominators():
    before = K.make_scores([{"i": i, "correct": c} for i, c in enumerate([1, 1, 1, 0])])
    after = K.make_scores([{"i": i, "correct": c} for i, c in enumerate([1, 0, 1, 1])])
    assert (before.accuracy, before.correct, before.n) == (0.75, 3, 4)
    r = K.retention(before, after, on=["i"])
    assert r["retention"] == 2 / 3 and r["paired_accuracy"] == 2 / 4 and r["k"] == 2
    assert before.summary()["accuracy"] == 0.75


def test_span_tokens_tinypy_and_bpe_rules():
    tok = TinyPyTokenizer(1)
    text = "ab = 1\nmifz = ab"
    ids, offs = K.encode(tok, text)
    assert tok.decode(ids) == "ab=1\nmifz=ab"
    cover, aligned = K.span_tokens(text, offs, 7, 11)          # 'mifz' -> m | if | z
    assert [text[offs[k][0]:offs[k][1]] for k in cover] == ["m", "if", "z"] and aligned
    # byte-level BPE: leading whitespace is not part of the name; a token crossing the end is
    offs = [(0, 1), (1, 4), (4, 6)]                            # 'x', ' ab', 'c='
    assert K.span_tokens("x abc=", offs, 2, 4) == ([1], True)
    assert K.span_tokens("x abc=", offs, 2, 5) == ([1, 2], False)


def test_best_candidate_and_ties():
    assert K.best_candidate([1.0, 3.0, 2.0]) == (1, 1)
    assert K.best_candidate([3.0, 3.0, 2.0]) == (0, 2)
    assert K.best_candidate([3.0, 3.0 + 1e-13]) == (0, 2)     # within tolerance: a tie


def test_predict_and_rank_on_tiny_model():
    model, tok = tiny_tracer(), TinyPyTokenizer(2)
    ds = Dataset([Record("ab = 1\nb = ab", [Span("variable", 0, 2, "ab", 0, 0),
                                            Span("variable", 11, 13, "ab", 0, 1)])])
    pos = lambda r, ids, offs: [{"positions": K.span_tokens(r.code, offs, s.start, s.end)[0]}
                                for s in r.spans if s.occurrence]
    s = K.predict_at_positions(model, tok, ds, pos)
    assert s.n == 1 and s.per_item.n_positions[0] == 2
    cands = lambda r: [K.Candidate(r.code, "a"), K.Candidate(r.code + "1", "b")]
    s = K.rank_candidates(model, tok, ds, cands, "sum_logprob", gold_fn=lambda r, c: 0)
    lp = K.token_logprobs(model, tok, [ds[0].code])[0]
    assert s.per_item.scores[0][0] == pytest.approx(float(lp.sum()))
    assert s.n == 1 and s.per_item.n_candidates[0] == 2


# ============================================================================ TinyPy scoring rules
def original_rq2(tpt, generated_output, prompt_length, example_output):
    """simple_arch.py lines 397-406, verbatim (tpt = the original tokenizer)."""
    generated_output_str = " ".join(tpt.decode(generated_output)[prompt_length:])
    generated_output_clean = generated_output_str.split(" \n\n")[0]
    is_hard = generated_output_clean == example_output
    gen_last = generated_output_clean.strip().split('\n')[-1]
    ref_last = example_output.strip().split('\n')[-1]
    is_soft = gen_last == ref_last
    return is_hard, (not is_hard) and is_soft


def original_dry(tok, ids, ref_toks):
    """dry_framework_new/03_evaluation/eval_checkpoint.py run(), lines 91-94, verbatim."""
    toks = tok.decode(ids)
    if "\n\n" in toks:
        toks = toks[:toks.index("\n\n")]
    return int(toks == ref_toks)


class _Decoder:      # the original tokenizers' decode returns token strings
    def __init__(self, tok):
        self.tok = tok

    def decode(self, ids):
        return [self.tok.vocab[i] for i in ids]


def test_trace_outcomes_equal_original_rules():
    tok = TinyPyTokenizer(1)
    rec = tinypy_test_set(1)[0]
    prompt, output = T.prompt_and_output(rec)
    ref = tok.tokenize(output)
    ref_ids = tok.encode(output)
    blank, step = tok.ids["\n\n"], tok.ids["\n#STEP\n"]
    last_line_start = len(ref) - 1 - ref[::-1].index("\n")
    cases = {"exact": ref_ids + [blank, 7, 7], "no_stop": ref_ids + [7, 7],
             "soft": ref_ids[:3] + [step] + ref_ids[3:] + [blank],
             "early_stop": ref_ids[:5] + [blank] + ref_ids[5:],
             "blank_first": [blank] + ref_ids, "wrong_state": ref_ids[:-1] + [blank],
             "last_line_only": ref_ids[last_line_start + 1:] + [blank]}
    p = tok.encode(prompt)
    outcomes = {}
    for name, gen in cases.items():
        hard, soft, _ = T.rq2_outcome([tok.vocab[i] for i in gen], ref)
        assert (hard, soft) == original_rq2(_Decoder(tok), p + gen, len(p), " ".join(ref)), name
        assert T.dry_outcome([tok.vocab[i] for i in gen], ref)[0] == bool(
            original_dry(_Decoder(tok), gen, ref)), name
        outcomes[name] = (hard, soft)
    assert outcomes["exact"] == (True, False) and outcomes["soft"] == (False, True)
    assert outcomes["no_stop"] == (False, False)


def run_simple_arch(ckpt, data_dir, test, out, n_layer, n_head, n_embd):
    """Run the original simple_arch.py with a recorded patch: device cpu, model sizes."""
    code = (
        "import sys, pathlib\n"
        "src_path = sys.argv[1]\n"
        "src = pathlib.Path(src_path).read_text()\n"
        f"patch = [(\"device = f'cuda:{{0}}'\", \"device = 'cpu'\"), ('n_embd = 384', 'n_embd = {n_embd}'),"
        f" ('n_head = 16', 'n_head = {n_head}'), ('n_layer = 12', 'n_layer = {n_layer}')]\n"
        "for old, new in patch:\n"
        "    assert src.count(old) == 1, old\n"
        "    src = src.replace(old, new)\n"
        "sys.path.insert(0, str(pathlib.Path(src_path).parent))\n"
        "sys.argv = ['simple_arch.py', '--cptpth', sys.argv[2], '--datpth', sys.argv[3],"
        " '--tstpth', sys.argv[4], '--outpth', sys.argv[5]]\n"
        "exec(compile(src, src_path, 'exec'), {'__name__': '__main__'})\n")
    subprocess.run([PY, "-c", code, str(SIMPLE_ARCH), str(ckpt), str(data_dir) + "/", str(test),
                    str(out)], check=True, capture_output=True, cwd=out.parent)
    tables = {k: pd.read_csv(out / "infers" / f"{k}.csv") for k in ("hard", "soft", "fail")}
    return {k: sorted(v["all-generated-output"].str[:-1]) for k, v in tables.items()}


def ours_by_outcome(scores):
    t = scores.per_item
    return {"hard": sorted(t[t.correct].generated), "soft": sorted(t[~t.correct & t.soft].generated),
            "fail": sorted(t[~t.correct & ~t.soft].generated)}


@pytest.mark.skipif(not SIMPLE_ARCH.exists(), reason="release_2026 simple_arch.py absent")
def test_trace_exact_match_equals_simple_arch_on_tiny_model(tmp_path):
    model = tiny_tracer(3, n_layer=2, n_head=4, n_embd=48)
    ckpt = tmp_path / "tiny.pth"
    torch.save(model.state_dict(), ckpt)
    (tmp_path / "vocab_size.txt").write_text("52")
    test = write_test_file(tinypy_test_set(10), tmp_path / "test.txt")
    original = run_simple_arch(ckpt, tmp_path, tmp_path / "test.txt", tmp_path / "out", 2, 4, 48)
    ours = T.trace_exact_match(model, test)
    assert ours_by_outcome(ours) == original
    assert ours.n == 10


# ============================================================================ G-E1
CKPT, TEST = os.environ.get("CODELAB_TINYPY_CKPT"), os.environ.get("CODELAB_TINYPY_TEST")


@pytest.mark.slow
@pytest.mark.skipif(not (CKPT and TEST and Path(CKPT).exists() and Path(TEST).exists()
                         and SIMPLE_ARCH.exists()), reason="set CODELAB_TINYPY_CKPT/_TEST")
def test_gate_GE1_simple_arch_numbers(tmp_path):
    from codelab.models import load_legacy_checkpoint
    model = load_legacy_checkpoint(CKPT)
    texts = Path(TEST).read_text().split("\n\n")[:-1][:200]
    (tmp_path / "test.txt").write_text("\n\n".join(texts) + "\n\n")
    (tmp_path / "vocab_size.txt").write_text("52")
    cfg = model.config
    original = run_simple_arch(CKPT, tmp_path, tmp_path / "test.txt", tmp_path / "out",
                               cfg.n_layer, cfg.n_head, cfg.n_embd)
    ours = T.trace_exact_match(model, tinypy.read_trace_file(tmp_path / "test.txt"))
    counts = {k: len(v) for k, v in original.items()}
    print("G-E1 simple_arch", counts, "ours", ours.correct, ours["soft_correct"], ours["failures"])
    assert ours_by_outcome(ours) == original
    assert (ours.correct, ours["soft_correct"], ours["failures"]) == (
        counts["hard"], counts["soft"], counts["fail"])


# ============================================================================ repro tasks
def _repro():
    if not (REPRO / "interp.py").exists():
        pytest.skip("tiny_scale/repro absent")
    sys.path.insert(0, str(REPRO))
    import generality
    import interp
    from model import GPT
    return interp, generality, GPT


def test_first_divergence_and_name_endings_equal_repro():
    interp, generality, GPT = _repro()
    ours_model = tiny_tracer(5, n_layer=2, n_head=4, n_embd=48)
    theirs = GPT(52, n_layer=2, n_head=4, n_embd=48).eval()
    theirs.load_state_dict(ours_model.state_dict(), strict=False)
    rv = tinypy_test_set(9, seed=7)
    examples = [r.code + "\n" + r.target for r in rv]
    ref = interp.score_tf(theirs, examples, torch.device("cpu"), batch=4, amp=False)
    fd = T.first_divergence(ours_model, rv, batch_size=4)
    assert list(fd.per_item.correct.astype(int)) == list(ref["hard"])
    expected = [interp.CLASSES[c] if c >= 0 else None for c in ref["first_fail"]]
    assert list(fd.per_item.first_wrong_class) == expected
    assert [(-1 if f is None or pd.isna(f) else int(f)) for f in fd.per_item.first_wrong] == \
        list(ref["first_fail_pos"])
    assert fd.per_item.nll.tolist() == pytest.approx(ref["nll"].tolist(), rel=1e-5)
    ref = generality.summarise(generality.end_decisions(theirs, examples, torch.device("cpu"),
                                                        batch=4, amp=False))
    ne = T.name_endings(ours_model, rv, batch_size=4)
    for key in ("end", "cont", "bal", "exact", "n_end", "n_cont", "end_by_len"):
        assert ne[key] == ref[key], key


# ============================================================================ edits
def test_noop_edit_gives_same_results():
    model, test = tiny_tracer(1), tinypy_test_set(4)
    plain = T.trace_exact_match(model, test, definition="dry")
    edited = T.trace_exact_match(model, test, definition="dry",
                                 edits=[Scale("L0.attn.head0.output", 1.0)])
    assert list(plain.per_item.generated) == list(edited.per_item.generated)
    fd = T.first_divergence(model, test, edits=[Scale("L1.mlp.out", 1.0)])
    assert list(fd.per_item.nll) == pytest.approx(list(T.first_divergence(model, test).per_item.nll),
                                                 rel=1e-5)
    ablated = T.first_divergence(model, test, edits=[Scale("L1.mlp.out", 0.0)])
    assert list(ablated.per_item.nll) != pytest.approx(list(fd.per_item.nll), rel=1e-5)


def test_generate_and_check_cache_equals_recompute():
    """Under edits, generate_and_check decodes with a KV cache (hooks.generate); cache=False
    reruns the whole sequence each step. Same tokens, on TinyTracer and GPT-BigCode, with
    position-restricted and attention-pattern edits."""
    from codelab import models
    from codelab.interp import SetPattern, Zero
    tok = TinyPyTokenizer(2)
    test = tinypy_test_set(5)
    prompt = lambda r: T.prompt_and_output(r)[0]
    keep = lambda r, ids: {"correct": False, "ids": list(ids)}
    edits = [Zero("L1.attn.head0.output", positions=list(range(20, 200, 3))),
             SetPattern("L0.attn.head1.pattern", keys=[2, 5], positions=list(range(30, 200, 7))),
             Scale("L1.mlp.out", 0.8)]
    for model in (tiny_tracer(2), models.new("gpt_bigcode-19m", vocab_size=52, seed=0,
                                             n_layer=2).eval()):
        fast = K.generate_and_check(model, tok, test, prompt, keep, 25, edits=edits,
                                    batch_size=3, sort_key=lambda r: len(r.code))
        slow = K.generate_and_check(model, tok, test, prompt, keep, 25, edits=edits,
                                    batch_size=3, sort_key=lambda r: len(r.code), cache=False)
        assert list(fast.per_item.ids) == list(slow.per_item.ids)
        plain = K.generate_and_check(model, tok, test, prompt, keep, 25, batch_size=3)
        assert list(plain.per_item.ids) != list(fast.per_item.ids)   # the edits do something


# ============================================================================ benchmarks
PROBLEMS = [
    {"task_id": "T/0", "entry_point": "add", "prompt": "def add(a, b):\n",
     "test": "def check(f):\n    assert f(1, 2) == 3\n"},
    {"task_id": "T/1", "entry_point": "neg", "prompt": "def neg(x):\n",
     "test": "def check(f):\n    assert f(4) == -4\n"},
    {"task_id": "T/2", "entry_point": "loop", "prompt": "def loop(n):\n",
     "test": "def check(f):\n    assert f(1) == 1\n"},
]
COMPLETIONS = {"def add(a, b):\n": "    return a + b\nprint('extra')\n",      # passes (cut)
               "def neg(x):\n": "    return x\n\ndef other():\n    pass",          # wrong answer
               "def loop(n):\n": "    while True:\n        pass\n"}                  # times out


def test_benchmark_pass_fail_and_timeout(tmp_path):
    path = tmp_path / "bench.jsonl"
    path.write_text("".join(json.dumps(p) + "\n" for p in PROBLEMS))
    fake = lambda model, tok, prompts, n, edits, device: [COMPLETIONS[p] for p in prompts]
    isolate = B._can_unshare()
    s = B.pass_at_1(None, None, B.load_benchmark(path), generator=fake, timeout=3,
                    isolate=isolate, workers=3)
    t = s.per_item.set_index("task_id")
    assert t.loc["T/0", "correct"] and t.loc["T/0", "completion"] == "    return a + b\n"
    assert t.loc["T/0", "stopped"]
    assert not t.loc["T/1", "correct"] and "AssertionError" in t.loc["T/1", "message"]
    assert not t.loc["T/2", "correct"] and t.loc["T/2", "message"] == "TIMEOUT"
    assert s.accuracy == pytest.approx(1 / 3)
    assert B.truncate_completion("x = 1", "def f(): ") == ("x = 1", False)


def test_hf_generation_paths_agree():
    """Left-padded HF generation: model.generate == the hooked loop under a no-op edit, and
    r3b_generate's stopped output is a prefix of the full greedy continuation."""
    from codelab import models
    model = models.new("gpt_bigcode-19m", vocab_size=52, seed=0, n_layer=2).eval()
    tok = TinyPyTokenizer(2).to_hf()
    prompts = [tok("ab=1\nif ab<3:\n\t")["input_ids"], tok("x=2\n")["input_ids"]]
    plain = K.greedy_generate(model, prompts, 12)
    hooked = K.greedy_generate(model, prompts, 12, edits=[Scale("L0.attn.head0.output", 1.0)])
    assert plain == hooked
    texts = ["ab=1\nif ab<3:\n\t", "x=2\n"]
    stopped = B.r3b_generate(model, tok, texts, 12, batch_size=2)
    for text, ids, out in zip(texts, plain, stopped):
        assert tok.decode(ids).startswith(out.rstrip(";"))     # ';' = the fallback pad id 0


def test_rename_prompt_keeps_entry_point():
    from codelab.data import names
    rec = Record("def add(a, b):\n    c = a\n",
                 meta={"entry_point": "add", "task_id": "x"})
    out = B.rename_prompt(rec, names.fresh(seed=0))
    assert out.code.startswith("def add(") and "a, b" not in out.code and out.meta["renamed"]


# ============================================================================ G-E2
def _october(kinds, tmp, env_extra):
    """Run the October runner (this file's __main__) for each kind, in parallel processes."""
    env = {**os.environ, "PYTHONHASHSEED": "0", "PYTHONPATH": str(OCTOBER_CORE), **env_extra}
    procs = {k: subprocess.Popen([PY, __file__, "october", k, str(SNAP), str(tmp / f"{k}.json")],
                                 env=env, cwd=tmp, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.PIPE) for k in kinds}
    for k, p in procs.items():
        _, err = p.communicate()
        assert p.returncode == 0, err.decode()[-2000:]
    return {k: json.loads((tmp / f"{k}.json").read_text()) for k in kinds}


@pytest.fixture(scope="module")
def october(tmp_path_factory):
    if not (SNAP / "config.json").exists() or not (PAPER_CACHE / "real6_corpus.json").exists():
        pytest.skip("19M snapshot or its eval corpus absent")
    tmp = tmp_path_factory.mktemp("october")
    cache = tmp / "cache"
    shutil.copytree(PAPER_CACHE, cache)          # the library may write caches: never in place
    env = {"WHYSCALE_CACHE": str(cache), "RENAMING_WORK": str(tmp / "work"),
           "OMP_NUM_THREADS": "6"}
    out = _october(["decmech", "varmisuse"], tmp, env)
    return {"dm": out["decmech"], "vm": out["varmisuse"]}


@pytest.fixture(scope="module")
def snap():
    from codelab import models
    torch.set_num_threads(8)
    model, tok = models.load(str(SNAP))
    return model, tok


@pytest.mark.slow
def test_gate_GE2_idrep(october, snap):
    d = october["dm"]["idrep"]
    s = {n: C.idrep(*snap, C.records_from_curve_views(d["items"], n)) for n in (0, 4)}
    r = K.retention(s[0], s[4], on=["function", "occurrence_index"])
    print("G-E2 idrep October", d["N0"], d["N4_retention"], "ours", s[0].correct, s[0].n,
          r["k"], r["n_before_correct"])
    assert (s[0].correct, s[0].n) == (d["N0"]["k"], d["N0"]["n"])
    assert (s[4].correct, s[4].n) == (d["N4"]["k"], d["N4"]["n"])
    assert (r["k"], r["n_before_correct"]) == (d["N4_retention"]["k"], d["N4_retention"]["n"])


@pytest.mark.slow
def test_gate_GE2_misuse_localization(october, snap):
    d = october["dm"]["vmloc"]
    for n in (0, 1):
        s = C.misuse_localization(*snap, C.records_from_vmloc_items(d["items"], n))
        print("G-E2 vmloc N%d October" % n, sum(d["loc"][str(n)]), "ours", s.correct, "of", s.n)
        assert list(s.per_item.correct) == d["loc"][str(n)]
        assert list(s.per_item.joint) == d["joint"][str(n)]


@pytest.mark.slow
def test_gate_GE2_misuse_detection(october, snap):
    d = october["vm"]
    for n in (0, 1):
        s = C.misuse_detection(*snap, C.records_from_misuse_items(d["items"], n))
        print("G-E2 detection N%d October" % n, sum(d["correct"][str(n)]), "ours", s.correct, s.n)
        assert list(s.per_item.correct) == d["correct"][str(n)]
    assert d["accuracy"] == pytest.approx(sum(d["correct"]["0"]) / len(d["correct"]["0"]))


@pytest.mark.slow
def test_gate_GE2_cloze(october, snap):
    d = october["dm"]["cloze"]
    views = {n: C.records_from_cloze_items(d["items"], n) for n in (0, 1)}
    cands = C.cloze_candidates(views[0])
    s = {n: C.cloze(*snap, ds, cands) for n, ds in views.items()}
    safe0 = s[0].per_item[s[0].per_item.safe]
    r = K.retention(safe0, s[1].per_item[s[1].per_item.safe], on=["id"])
    print("G-E2 cloze October", d["N0_accuracy_safe"], d["N1_retention_safe"], "ours",
          int(safe0.correct.sum()), len(safe0), r["k"], r["n_before_correct"])
    assert (int(safe0.correct.sum()), len(safe0)) == (d["N0_accuracy_safe"]["k"],
                                                      d["N0_accuracy_safe"]["n"])
    assert (r["k"], r["n_before_correct"]) == (d["N1_retention_safe"]["k"],
                                               d["N1_retention_safe"]["n"])


@pytest.mark.slow
def test_gate_GE2_nonidentifier(october, snap):
    d = october["dm"]["comp"]
    s = {v: C.nonidentifier(*snap, C.records_from_views(d["texts"], d["occs"], v))
         for v in ("identity", "samelen")}
    keyed = {v: x.per_item.dropna(subset=["position_key"]) for v, x in s.items()}
    r = K.retention(keyed["identity"], keyed["samelen"], on=["function", "position_key"])
    print("G-E2 nonident October", d["identity"], d["retention"], "ours", s["identity"].correct,
          s["identity"].n, r["k"], r["n_before_correct"])
    assert (s["identity"].correct, s["identity"].n) == (d["identity"]["k"], d["identity"]["n"])
    assert (s["samelen"].correct, s["samelen"].n) == (d["samelen"]["k"], d["samelen"]["n"])
    assert (r["k"], r["n_before_correct"]) == (d["retention"]["k"], d["retention"]["n"])


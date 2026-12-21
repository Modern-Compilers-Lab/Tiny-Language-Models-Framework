"""Shared by the TinyLM-paper questions (Ibrahim's pipeline): their generators, retraining a
TinyTracer with its 24 (or 30) snapshots, their stored checkpoints and logs, and scoring.

Library candidates: `trained` (train.trained_model returns only the final model, not the
snapshots), `stored_checkpoints`, `log_accuracy` (reading simple_arch.py / eval.py logs).
"""
import re
from pathlib import Path

from tinylm import evaluate, models, profile, train
from tinylm.data import names, tinypy
from tinylm.data.tinypy import legacy as generators
from tinylm.data.tokenizers import _TINYPY_TOKENS, TinyPyTokenizer
from tinylm.store import stored

BETA_TOKENS = ["for", "in", "range", "(", ")"]


def tokenizer(language="alpha"):
    """Ibrahim's tokenizer (version 1): 52 tokens for alpha; for beta their beta_0.X tokenizer,
    which adds for/in/range/( and ) (57 tokens, ids by the same stable length sort).
    Library candidate: TinyLM has no beta tokenizer."""
    tok = TinyPyTokenizer(1)
    if language.startswith("beta"):
        tok.vocab = sorted(_TINYPY_TOKENS + BETA_TOKENS, key=len, reverse=True)
        tok.pattern = "|".join(re.escape(t) for t in tok.vocab) + "|[^ ]+?"
        tok.regex = re.compile(tok.pattern)
        tok.ids = {t: i for i, t in enumerate(tok.vocab)}
    return tok


TOKENIZER = tokenizer("alpha")


class Subword:
    """Ibrahim's subword tokenizers of TinyLM tab:combined-ablation, files in
    research_question_1/data_generation/{alpha,beta}_0.X/: "bbpe" = byte-level BPE
    (bpe_tokenizer.json, 512 entries), "sp" = SentencePiece unigram (sp_unigram_newest.model;
    needs the sentencepiece package). Library candidate: subword TinyPy tokenizers."""

    def __init__(self, kind, language="alpha"):
        folder = rq1_script(language).parent
        if kind == "bbpe":
            from tokenizers import Tokenizer
            self.core = Tokenizer.from_file(str(folder / "bpe_tokenizer.json"))
            self.vocab_size = self.core.get_vocab_size()
            self.encode = lambda text: self.core.encode(text).ids
            self.decode = lambda ids: self.core.decode(ids)
        else:
            import sentencepiece
            self.core = sentencepiece.SentencePieceProcessor(model_file=str(folder / "sp_unigram_newest.model"))
            self.vocab_size = self.core.get_piece_size()
            self.encode = lambda text: self.core.encode(text)
            self.decode = lambda ids: self.core.decode(ids)


def make_tokenizer(name="cl", language="alpha"):
    """"cl" (character level, Ibrahim's v1 tokenizer), "bbpe" or "sp"."""
    return tokenizer(language) if name == "cl" else Subword(name, language)
TEST_SIZE = 1024                         # simple_arch.py scores examples[:1024] of a 2,048 test file
OOD_SETS = {"LS": "longer_snippets", "DN": "deeper_nesting", "DCF": "denser_snippets",
            "MO": "mixed_ops", "UV": "hidden_variables"}


def rq1_script(language="alpha", variant=None):
    """Generator of TinyLM Sec. q2: research_question_1/data_generation/{language}/[OOD/variant/]."""
    folder = generators._RQ1 / (language if "." in language else f"{language}_0.X")
    return folder / "OOD" / variant / generators._SCRIPT if variant else folder / generators._SCRIPT


def programs(script, n, seed=generators.RQ_BASE_SEED, rarity=None, spec="alpha", num_processes=64):
    """n programs written by one of Ibrahim's generator scripts, unchanged. Smoke: TinyLM's
    native generator, at most 24 programs (the original scripts need many processes).
    num_processes changes the programs, not only the speed: the scripts draw variable names
    from a series that advances by the number of workers (next_rand, step = nb_workers)."""
    if profile.smoke():
        policy = names.coverage(max(rarity or 0.1, 0.01), seed=0)   # native needs >= 1 name per length
        return tinypy.generate(spec, n=min(n, 24), seed=seed % 1000, names=policy)
    return generators.generate_rq(n, seed=seed, rarity=rarity, script=str(script), num_processes=num_processes)


@stored("models", version=1)
def trained(script, n, seed=1, rarity=None, spec="alpha", snapshots=24, preset="tinytracer-21m",
            vocab_size=52, overrides=(), smoke=False, tokenizer_name="cl", out=None):
    """Ibrahim's training run: generate n programs, split test/val/train positionally
    (data_preparation_CB_parallel.py), train one epoch (OPT recipe) with `snapshots` snapshots.
    The folder holds snapXXX/ (TinyLM models), history.json, tokens/ and test.txt."""
    tok = make_tokenizer(tokenizer_name, spec.split("_")[0])
    vocab_size = tok.vocab_size if tokenizer_name != "cl" else vocab_size
    if (out / "tokens" / "header.json").exists() and (out / "test.txt").exists():
        # an earlier attempt at this same item packed its data and then failed; the store keeps
        # the .partial folder, and pack writes header.json last, so the stream is complete
        print(f"[tinylm_tracers.trained] reusing the packed data in {out}", flush=True)
        stream = train.TokenStream(out / "tokens")
    else:
        if smoke or profile.smoke():
            data = tinypy.to_texts(programs(script, n, generators.RQ_BASE_SEED, rarity, spec), "trace")
            (out / "test.txt").write_text("".join(data[:4]))
            stream = train.pack(data[8:], tok, out / "tokens", eos_token_id=None, vocab_size=vocab_size)
        else:
            # CPU step, stored separately and seed-independent (run it alone on a CPU node
            # first, e.g. nesting_depth --source data); same stream and test.txt as before
            data = rq_data(script, n, rarity, spec, tokenizer_name, vocab_size)
            (out / "test.txt").write_text((data / "test.txt").read_text())
            stream = train.TokenStream(data / "tokens")
    recipe = train.TINYTRACER.but(seed=seed, snapshots=snapshots)
    sizes = dict(overrides)
    if smoke:
        recipe = recipe.but(context=64, batch_sequences=8, micro_batch=8, total_steps=4, epochs=None,
                            snapshots=2, precision="fp32", distributed="none")
        sizes.update(n_layer=2, n_head=4, n_embd=32)
    net = models.new(preset, vocab_size=vocab_size, seed=seed, **sizes)
    train.train(net, recipe, {"main": stream}, out)
    return out


@stored("tokens", version=1)
def rq_data(script, n, rarity=None, spec="alpha", tokenizer_name="cl", vocab_size=52, out=None):
    """CPU step of `trained`: their script's n programs, split and packed (_stream_rq) into
    tokens/ and test.txt. No seed in the key: the script runs at RQ_BASE_SEED for every model
    seed, so seeds 2, 3, ... reuse it and their GPU jobs only train. Hours of CPU at n = 20M."""
    tok = make_tokenizer(tokenizer_name, spec.split("_")[0])
    _stream_rq(script, n, rarity, tok, vocab_size, out)
    return out


def _stream_rq(script, n, rarity, tok, vocab_size, out, chunk=1_000_000):
    """Their script's text, unparsed and streamed: programs arrive in chunks while the script runs
    (legacy.generate_rq_stream), are split positionally as generators.rq_split (first 2,048 ->
    test.txt, next 10,000 -> validation, unused, the rest -> train) and the train programs are
    packed chunk by chunk (train.PackWriter). Same test.txt and token stream as rq_split +
    train.pack on generate_rq_texts, without holding the set in memory (300M programs)."""
    test_n, val_n = 2048, 10_000
    test, seen = [], 0
    writer = train.PackWriter(out / "tokens", tok, eos_token_id=None, vocab_size=vocab_size)

    def consume(texts):
        nonlocal seen
        start, seen = seen, seen + len(texts)
        if start < test_n:
            test.extend(texts[:test_n - start])
        writer.add(texts[max(0, test_n + val_n - start):])

    generators.generate_rq_stream(n, consume, generators.RQ_BASE_SEED, rarity, script=script,
                                  chunk=chunk)
    (out / "test.txt").write_text("".join(test))
    return writer.close()


def finished(function, *args, **kwargs):
    """The finished store folder that `function(*args, **kwargs)` would return, or None; never
    computes. For cells that only read an existing item (trajectory scoring of a retrain)."""
    import inspect
    from tinylm import store
    bound = inspect.signature(function.__wrapped__).bind_partial(*args, **kwargs)
    bound.apply_defaults()
    arguments = {k: v for k, v in bound.arguments.items() if k != "out"}
    key = store.key_of(function.__wrapped__.__qualname__, function.stored_version, arguments)
    folder = profile.store_root() / function.stored_kind / f"{function.__name__}-{key}"
    return folder if folder.exists() else None


def snapshots(folder):
    """The snapshots of a `trained` folder in training order (24 = one per 1M programs)."""
    return sorted(Path(folder).glob("snap*/"))


def _device():
    """cuda when a GPU is visible (lanes), else cpu: the evaluators run on the model's device."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_snapshot(path):
    return models.load(path)[0].to(_device()).eval()


def stored_checkpoints(folder, pattern="*.pth"):
    """Ibrahim's checkpoint files in training order (checkpoint_0.04.pth ... 1.00.pth; best-model.pth last)."""
    def order(p):
        m = re.search(r"([\d.]+)\.pth$", p.name)
        return float(m.group(1).rstrip(".")) if m else 1e9
    return sorted(Path(folder).glob(pattern), key=order)


def load_checkpoint(path):
    return models.load_legacy_checkpoint(path).to(_device()).eval()


def score(model, dataset, **kw):
    """Hard and soft exact match as simple_arch.py, on the first 1,024 programs. Batches of 64 as
    their eval; when a set does not fit on the GPU (beta's long traces at batch 64 needed > 80 GB on
    an A100), retry with half the batch until it fits (greedy decoding: same items, same rule)."""
    import torch
    batch = kw.pop("batch_size", None) or 64
    while True:
        try:
            return evaluate.trace_exact_match(model, list(dataset)[:TEST_SIZE], definition="rq2",
                                              batch_size=batch, **kw)
        except torch.OutOfMemoryError:
            if batch == 1:
                raise
            torch.cuda.empty_cache()
            batch //= 2
            print(f"[tinylm_tracers.score] CUDA out of memory: retrying with batch {batch}", flush=True)


LOG_RE = re.compile(r"hard-accuracy:\s*(\d+)\s*=\s*([\d.]+)%(?:.|\n)*?soft-accuracy:\s*(\d+)\s*=\s*([\d.]+)%")


def log_accuracy(path):
    """(hard %, soft %) printed by simple_arch.py / eval.py in a model-eval.log (None if absent)."""
    text = Path(path).read_text(errors="replace")
    m = LOG_RE.search(text)
    if m:
        return float(m.group(2)), float(m.group(4))
    m = re.search(r"hard-accuracy:\s*(\d+)\s*=\s*([\d.]+)%", text)
    return (float(m.group(2)), None) if m else (None, None)


# Test-set names in Ibrahim's eval folders -> the paper's keys (OOD_SETS, "ID", D6..D9).
# experiment_reboot (exp1-exp4, simple_alpha): eval_jobs1_<checkpoint>.pth_<title>; the titles are
# paired with the test files in exp1_alpha/scheduler.py (ID: 20m/test.txt, OOD_Deeper:
# OOD/deeper_nesting, OOD_Denser: denser_snippets, OOD_Hidden_variables: hidden_variables,
# OOD_Longer_snippets: longer_snippets, OOD_Mixed_ops: mixed_ops; checked 17 Dec, and the
# exp4/exp1 beta logs equal the printed tab:combined-ablation-extended rows under this map).
# OOD_Hidden_numbers is not one of the paper's five sets: kept as "HN".
# the_great_ablation / older schedulers: eval_checkpoints<run>_<title>, titles id, ood_L, ood_D,
# ood_MIX, ood_IF, ood_oov on the older alpha_0_OOD/alpha_0_{L,D,MIX,IF,OOV} files
# (3Evaluations/scheduler/scheduler.py); mapped by name only, no printed number comes from them.
LOG_TESTS = {"ID": "ID", "OOD_Longer_snippets": "LS", "OOD_Deeper": "DN", "OOD_Denser": "DCF",
             "OOD_Mixed_ops": "MO", "OOD_Hidden_variables": "UV", "OOD_Hidden_numbers": "HN",
             "id": "ID", "ood_L": "LS", "ood_D": "DN", "ood_IF": "DCF", "ood_MIX": "MO", "ood_oov": "UV",
             **{f"D{d}": f"D{d}" for d in range(1, 11)}}
LOG_FOLDER_RE = re.compile(r"eval_(?:jobs\d+_(?P<file>best-model\.pth|checkpoint_(?P<fraction>[\d.]+?)\.pth)"
                           r"|checkpoints(?P<run>\d+))_(?P<set>.+?)(?:_p_(?P<level>[\d.]+))?")


def log_folder(name, snapshots=None):
    """One of their eval folder names -> dict(test=<paper key, or their title if unknown>, set=<their
    title>, checkpoint_file, fraction (training fraction of checkpoint_X.pth), checkpoint (round(
    fraction x snapshots), 1-based as the stored / retrain cells number them), eval_run (the N of
    eval_checkpointsN), level (the _p_<level> suffix of the diversity sweep))."""
    m = LOG_FOLDER_RE.fullmatch(name)
    if not m:
        return dict(test=LOG_TESTS.get(name, name), set=name, checkpoint_file=None, fraction=None,
                    checkpoint=None, eval_run=None, level=None)
    fraction = float(m["fraction"]) if m["fraction"] else None
    return dict(test=LOG_TESTS.get(m["set"], m["set"]), set=m["set"], checkpoint_file=m["file"],
                fraction=fraction,
                checkpoint=round(fraction * snapshots) if fraction is not None and snapshots else None,
                eval_run=int(m["run"]) if m["run"] else None, level=float(m["level"]) if m["level"] else None)


def log_row(log, snapshots=None, **row):
    """One model-eval.log as a row: the folder's keys (log_folder), hard and soft as fractions
    (None when the log has no accuracy line: an unfinished eval), and the path."""
    hard, soft = log_accuracy(log)
    return dict(row, **log_folder(Path(log).parent.name, snapshots),
                hard=None if hard is None else hard / 100, soft=None if soft is None else soft / 100,
                path=str(log))


# ------------------------------------------------------------------ TinyLM Sec. q2 (OOD)
TEST_SETS = ["ID", *OOD_SETS]


def stored_test_file(language, key, id_folder):
    """Ibrahim's stored test file of one set, relative to ibrahim_datasets (layout checked on the original machine):
    ID: experiment_reboot/{language}_0.X/{id_folder}/test.txt (id_folder 20m or 300m);
    OOD: experiment_reboot/{language}_0.X/OOD/{variant}/data/test.txt, except alpha's longer_snippets
    and denser_snippets, which exist only as .../data_archive/test.txt."""
    base = f"experiment_reboot/{language}_0.X"
    if key == "ID":
        return f"{base}/{id_folder}/test.txt"
    variant = OOD_SETS[key]
    data = "data_archive" if language == "alpha" and variant in ("longer_snippets", "denser_snippets") else "data"
    return f"{base}/OOD/{variant}/{data}/test.txt"


# Their OOD test sets were generated with --num-processes 4 (checked 17 Dec on the original machine: P=4
# reproduces their alpha DCF test file 1,024/1,024 and UV/MO/DN 1,001/1,024; P=64 reproduces
# 0-5). With P >= 8 the scripts' 2-letter name series (pool int(676/100) = 6 <= step) returns
# one constant name, so programs reuse variables about 4x more often (DCF 0.37 vs 0.08
# re-assignments per program) and are easier to trace (alpha DCF +6-9, LS +13-19 points).
# Their training sets (20m) were generated with 64 processes, as our retrains are.
OOD_PROCESSES = 4
OOD_SNIPPETS = 10_000         # their --num-snippets for every OOD set (stats.txt: 10,004 = 4 x 2,501 generated)


def ood_programs(language, key, n=2 * TEST_SIZE):
    """Test programs of one OOD variant, regenerated with its RQ1 generator (rarity fixed inside
    the script) and their process count; the first 2,048 are the test split, as
    data_preparation_CB_parallel.py. alpha LS differs from their file even so: the
    longer_snippets script was edited on 21 Jun 2026, after their test file (9 Apr)."""
    if profile.smoke():
        return programs(rq1_script(language, OOD_SETS[key]), n, rarity=None, spec=language)
    # the per-worker batch is remaining // P + 1, so n changes the order: generate their 10,000
    return programs(rq1_script(language, OOD_SETS[key]), OOD_SNIPPETS, rarity=None, spec=language,
                    num_processes=OOD_PROCESSES)[:n]


def ood_test_sets(language, n=2 * TEST_SIZE, regenerated=True, keys=None):
    """The OOD sets a retrain is scored on: their stored test files under the plain keys (the sets
    the paper and the stored cells use) and, if `regenerated`, the regenerated sets as regen<key>
    where they differ from their file.
    Smoke, or a profile without ibrahim_datasets (their files are on the original machine only): the regenerated
    sets under the plain keys (equal to their files for 7 of 10; see OOD_PROCESSES)."""
    keys = list(keys or OOD_SETS)
    if profile.smoke() or not profile.has("ibrahim_datasets"):
        return {k: ood_programs(language, k, n) for k in keys}
    sets = {k: tinypy.read_trace_file(profile.path("ibrahim_datasets") / stored_test_file(language, k, "20m"))
            for k in keys}
    if regenerated:   # a regenerated set equal to their file (7 of 10, checked 17 Dec) is not scored twice
        for k in keys:
            regen = ood_programs(language, k, n)
            if [r.code for r in regen] != [r.code for r in list(sets[k])[:len(regen)]]:
                sets[f"regen{k}"] = regen
    return sets


def score_sets(net, sets, language="alpha", tokenizer_name="cl", **row):
    """Hard and soft match on every test set; one dict per set."""
    out = []
    for name, data in sets.items():
        if tokenizer_name == "cl":
            s = score(net, data, tokenizer=tokenizer(language))
            hard, soft, n = s.accuracy, s["soft_accuracy"], s.n
        else:
            hard, soft, n = score_text(net, data, make_tokenizer(tokenizer_name, language))
        out.append(dict(row, language=language, test=name, n=n, hard=hard, soft=soft))
    return out


def score_text(net, dataset, tok, batch_size=64, extra_tokens=5):
    """Hard / soft match for a subword tokenizer, on decoded text: greedy continuation of
    code + '#STEP', cut at the first blank line; hard = equal to the reference trace, soft = not
    hard but the last line equal (simple_arch.py's rule on text instead of token strings)."""
    from tinylm.evaluate.kinds import greedy_generate
    from tinylm.evaluate.tinypy_tasks import prompt_and_output
    records = list(dataset)[:TEST_SIZE]
    hard = soft = 0
    for b in range(0, len(records), batch_size):
        batch = [prompt_and_output(r) for r in records[b:b + batch_size]]
        prompts = [tok.encode(p) for p, _ in batch]
        budget = max(len(tok.encode(o)) for _, o in batch) + extra_tokens
        for (_, ref), new in zip(batch, _generate_in_halves(greedy_generate, net, prompts, budget)):
            text = tok.decode(new).split("\n\n")[0].strip()
            h = text == ref.split("\n\n")[0].strip()
            hard += h
            soft += (not h) and text.split("\n")[-1] == ref.strip().split("\n")[-1]
    n = len(records)
    return hard / max(1, n), soft / max(1, n), n


def _generate_in_halves(generate, net, prompts, budget):
    """generate(net, prompts, budget), split in two halves (recursively) when the batch does not
    fit on the GPU, as score() does for the character-level sets: beta's long traces at batch 64
    can need more than 80 GB with ALiBi's KV cache. Both halves keep the whole batch's budget,
    so every program gets the same number of new tokens as in one batch."""
    import torch
    try:
        return generate(net, prompts, budget)
    except torch.OutOfMemoryError:
        if len(prompts) == 1:
            raise
    torch.cuda.empty_cache()           # outside the except, so the failed batch is freed
    half = len(prompts) // 2
    print(f"[tinylm_tracers.score_text] CUDA out of memory: retrying {len(prompts)} prompts "
          f"as {half} + {len(prompts) - half}", flush=True)
    return (_generate_in_halves(generate, net, prompts[:half], budget)
            + _generate_in_halves(generate, net, prompts[half:], budget))

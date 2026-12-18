"""HumanEval and MBPP pass@1 (greedy), with optional renamed prompts, executed in a sandbox.

    s = humaneval(model, tok, "HumanEval.jsonl")                   # pass@1 = s.accuracy
    s = mbpp(model, tok, "mbpp_wtest.jsonl", rename=names.fresh(seed=1))
    out = r3b_benchmark("Qwen/Qwen2.5-Coder-0.5B", "results/R3/bench/sets")   # gate G-E3

Generation, stopping, post-processing and execution reproduce the original
supp_code/pretrained/code/r3b_eval.py + r3b_lib.py exactly (line numbers below refer to them):
  * prompts: tokenized without special tokens, left padding, pad = eos when missing
    (r3b_eval.py load 32-46, generate 68-93); unique prompts sorted, then longest first
    (r3b_eval.py 143, 74); greedy, max 384 new tokens (MAX_NEW_CODE, line 14); the prompt is cut
    to its last 1024 - 384 tokens for 158M GPT-BigCode models (line 141).
  * stop: every 8 new tokens, a row stops once a generated line starts in column 0 with a
    non-blank character (class Stop, 48-65).
  * post-processing: truncate_completion (r3b_lib.py 229-240); the program run is
    prompt + completion + "\\n\\n" + test + "\\n\\ncheck(entry_point)\\n" (test_program, 331-332).
  * r3b_eval2 / r3b_eval3 (Amendments 2 and 3): for StarCoder2 and 158M GPT-BigCode, code
    prompts lose their trailing newlines (version 2) or all trailing whitespace (version 3)
    before generation, truncation and execution (`strip_prompt`).
  * execution: run_program (r3b_lib.py 244-328): a fresh `python -I` process per program, the
    RUNNER guard, rlimits (4 GB memory, 16 MB files, 12 s CPU), a private temporary folder,
    `unshare -rn` for network isolation, a wall-clock timeout (10 s); identical programs once.

Data comes from local files only (no download):
  * HumanEval: HumanEval.jsonl from github.com/openai/human-eval (data/HumanEval.jsonl.gz,
    gunzipped), or ReCode's dataset-release/nominal/HumanEval.jsonl (same rows).
  * MBPP: ReCode's dataset-release/nominal/mbpp_wtest.jsonl (github.com/amazon-science/recode):
    the MBPP problems in HumanEval form (prompt with signature and docstring, test with a
    check function, entry_point). Raw MBPP (text / code / test_list) is not accepted.
  * the R3 prompt sets (all conditions, renamed ones included): results/R3/bench/sets/
    {humaneval,mbpp}.jsonl written by r3b_build.py; read them with r3b_rows.
Each JSONL row needs task_id, prompt, test, entry_point.

Not reproduced: r3b_eval's resumable generation cache and file outputs, its PY150 line
completion, and r3b_lib's interpreter path (PYEXEC, a Python 3.10 env): pass `python=` to use
the same interpreter, otherwise the current one runs the tests.
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import torch

from ..data.records import Dataset, Record, Span
from .kinds import generate_and_check, model_device, pad_id

MAX_NEW_CODE = 384           # r3b_eval.py line 14
CONTEXT_158M = 1024          # r3b_eval.py line 16 (CTX_158)


# ============================================================================ data
def _read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_benchmark(path, limit=None):
    """Rows of a HumanEval-form JSONL file as records: code = prompt, meta = task_id, test,
    entry_point (+ cond, k, mp when present, as in the R3 sets).

        problems = load_benchmark("HumanEval.jsonl")
    """
    rows = _read_jsonl(path)
    missing = {"task_id", "prompt", "test", "entry_point"} - set(rows[0]) if rows else set()
    if missing:
        raise ValueError(f"{path}: rows need task_id, prompt, test, entry_point (missing "
                         f"{sorted(missing)}); for MBPP use ReCode's mbpp_wtest.jsonl")
    records = [Record(r["prompt"], meta={"task_id": r["task_id"], "test": r["test"],
                                         "entry_point": r["entry_point"],
                                         **{k: r[k] for k in ("cond", "k", "bench") if k in r}})
               for r in rows]
    return Dataset(records[:limit] if limit else records)


def r3b_rows(sets_dir, bench, conds=None):
    """The R3 prompt set for one benchmark (sets/{bench}.jsonl), optionally some conditions
    only ('full', 'orig', 'one_nat', 'all_rand', ...)."""
    ds = load_benchmark(os.path.join(sets_dir, f"{bench}.jsonl"))
    return ds.filter(lambda r: conds is None or r.meta["cond"] in conds)


def rename_prompt(record, policy):
    """The record with the variables of its prompt renamed by a name policy (CodeLab's
    transforms.rename). The entry point is never renamed; names inside docstrings are left
    as they are. A prompt that does not parse is returned unchanged with meta renamed=False.
    This is a CodeLab convenience, not the R3 renaming (its renamed prompts are in the
    sets file: r3b_rows).

        renamed = rename_prompt(problem, names.fresh(seed=0))
    """
    from ..data import transforms
    try:
        rec = transforms.python_record(record.code)
    except SyntaxError:
        return Record(record.code, meta={**record.meta, "renamed": False})
    keep = {s.id for s in rec.spans_of("variable") if s.name == record.meta["entry_point"]}
    which = [s.id for s in rec.spans_of("variable") if s.id not in keep]
    out = transforms.rename(Record(rec.code, rec.spans, meta=dict(record.meta)), policy, which)
    return Record(out.code, meta={**record.meta, "renamed": True})


# ============================================================================ generation
class _Stop:
    """r3b_eval.py class Stop (lines 48-65): per-row stop, checked every `every` new tokens.
    code mode: a generated line starts in column 0 with a non-blank character (the prompt
    ends with a newline, so '\\n' is prepended unless the prompt was stripped); line mode: a
    newline was generated."""

    def __init__(self, tok, start, n, mode, dev, every=8, strip=False):
        self.tok, self.start, self.mode, self.every, self.strip = tok, start, mode, every, strip
        self.done = torch.zeros(n, dtype=torch.bool, device=dev)
        self.pat = re.compile(r"\n\S") if mode == "code" else re.compile(r"\n")

    def __call__(self, input_ids, scores, **kw):
        n = input_ids.shape[1] - self.start
        if n % self.every == 0:
            for i in range(input_ids.shape[0]):
                if not self.done[i]:
                    t = self.tok.decode(input_ids[i, self.start:], skip_special_tokens=True)
                    if self.pat.search(("\n" + t) if (self.mode == "code" and not self.strip) else t):
                        self.done[i] = True
        return self.done.clone()


def r3b_generate(model, tokenizer, prompts, max_new_tokens=MAX_NEW_CODE, batch_size=16,
                 max_prompt=100000, strip=False, device=None):
    """Greedy completions of `prompts` (texts) exactly as r3b_eval.py `generate` (lines 68-93):
    unique prompts sorted, longest first, left-padded batches, the Stop criterion; each
    completion decoded without special tokens. Returns one completion text per prompt.

        r3b_generate(model, tok, ["def add(a, b):\\n"], 64)
    """
    from transformers import StoppingCriteriaList
    dev = model_device(model, device)
    todo = sorted(set(prompts))
    enc = [tokenizer(p, add_special_tokens=False)["input_ids"][-max_prompt:] for p in todo]
    order = sorted(range(len(todo)), key=lambda i: -len(enc[i]))
    pad, done = pad_id(tokenizer), {}
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        T = max(len(enc[i]) for i in idx)
        inp = torch.full((len(idx), T), pad, dtype=torch.long)
        att = torch.zeros((len(idx), T), dtype=torch.long)
        for j, i in enumerate(idx):
            inp[j, T - len(enc[i]):] = torch.tensor(enc[i])
            att[j, T - len(enc[i]):] = 1
        stop = _Stop(tokenizer, T, len(idx), "code", dev, strip=strip)
        with torch.no_grad():
            g = model.generate(input_ids=inp.to(dev), attention_mask=att.to(dev),
                               max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                               pad_token_id=pad, stopping_criteria=StoppingCriteriaList([stop]))
        for j, i in enumerate(idx):
            done[todo[i]] = tokenizer.decode(g[j, T:], skip_special_tokens=True)
    return [done[p] for p in prompts]


def truncate_completion(gen, prompt):
    """r3b_lib.py truncate_completion (229-240): keep the generated text up to (not including)
    the first line that starts in column 0 with a non-whitespace character; the first line is
    exempt when the prompt does not end with a newline. -> (completion, stopped)

        truncate_completion("    return 1\\nprint(2)", "def f():\\n")   # ('    return 1\\n', True)
    """
    nl = prompt.endswith("\n")
    lines = gen.split("\n")
    out = []
    for i, line in enumerate(lines):
        if (i > 0 or nl) and line[:1].strip():
            return "\n".join(out) + ("\n" if out else ""), True
        out.append(line)
    return gen, False


def test_program(prompt, completion, test, entry_point):
    """r3b_lib.py test_program (331-332)."""
    return prompt + completion + "\n\n" + test + "\n\ncheck(%s)\n" % entry_point


# ============================================================================ execution
RUNNER = r'''
import sys, os, io
def _guard():
    import builtins, faulthandler, shutil, subprocess
    faulthandler.disable()
    builtins.exit = None; builtins.quit = None
    os.environ['OMP_NUM_THREADS'] = '1'
    for n in ('kill','system','putenv','remove','removedirs','rmdir','fchdir','setuid','fork','forkpty',
              'killpg','rename','renames','truncate','replace','unlink','fchmod','fchown','chmod',
              'chown','chroot','lchflags','lchmod','lchown','getcwd','chdir'):
        if hasattr(os, n): setattr(os, n, None)
    shutil.rmtree = None; shutil.move = None; shutil.chown = None
    subprocess.Popen = None
    builtins.help = None
    for m in ('ipdb','joblib','resource','psutil','tkinter'):
        sys.modules[m] = None
src = open(sys.argv[1], encoding='utf-8', errors='surrogatepass').read()
sys.stdin = io.StringIO('')
sys.stdout = io.StringIO()
_err = sys.stderr
sys.stderr = io.StringIO()
_guard()
try:
    exec(compile(src, 'prog', 'exec'), {'__name__': '__r3b__'})
except BaseException as e:
    _err.write('FAIL %s: %s' % (type(e).__name__, str(e)[:200]))
    _err.flush()
    os._exit(1)
_err.write('PASS'); _err.flush()
os._exit(0)
'''                                          # r3b_lib.py lines 244-273, verbatim


def _limits():
    """r3b_lib.py _limits (279-285): own session, 4 GB memory, 16 MB files, 12 s CPU, no core."""
    import resource
    os.setsid()
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (12, 14))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


_UNSHARE = None


def _can_unshare():
    global _UNSHARE
    if _UNSHARE is None:
        _UNSHARE = subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode == 0
    return _UNSHARE


def run_program(src, timeout=10.0, python=None, isolate=True, tmp=None):
    """Run one test program in its own process -> (passed, message). r3b_lib.py run_program.

    isolate=True requires `unshare -rn` (no network) and refuses to run without it, as the
    original; isolate=False runs without it (rlimits and the guard still apply).

        run_program("assert 1 + 1 == 2")         # (True, 'PASS')
        run_program("while True: pass", 2)       # (False, 'TIMEOUT')
    """
    if isolate and not _can_unshare():
        raise RuntimeError("unshare -rn not available: refusing to run without network isolation")
    d = tempfile.mkdtemp(prefix="x", dir=tmp)
    try:
        with open(d + "/prog.py", "w", encoding="utf-8", errors="surrogatepass") as f:
            f.write(src)
        with open(d + "/runner.py", "w") as f:
            f.write(RUNNER)
        env = {"PATH": "/usr/bin:/bin", "HOME": d, "TMPDIR": d, "PYTHONDONTWRITEBYTECODE": "1",
               "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1"}
        command = [python or sys.executable, "-I", d + "/runner.py", d + "/prog.py"]
        p = subprocess.Popen((["unshare", "-rn"] if isolate else []) + command, cwd=d, env=env,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.PIPE, preexec_fn=_limits)
        try:
            _, err = p.communicate(timeout=timeout)
            msg = err.decode("utf-8", "replace")[-300:]
            ok = p.returncode == 0 and msg.endswith("PASS")
            if not ok and not msg:
                msg = "EXIT %s" % p.returncode
        except subprocess.TimeoutExpired:
            ok, msg = False, "TIMEOUT"
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass
            try:
                p.communicate(timeout=5)
            except Exception:
                pass
        return ok, msg
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_many(programs, workers=24, timeout=10.0, **kwargs):
    """run_program on every program, in parallel threads; identical programs run once
    (r3b_lib.py run_many, 335-343). -> list of (passed, message)."""
    todo = sorted(set(programs))
    with ThreadPoolExecutor(workers) as ex:
        done = dict(zip(todo, ex.map(lambda s: run_program(s, timeout, **kwargs), todo)))
    return [done[p] for p in programs]


# ============================================================================ pass@1
def pass_at_1(model, tokenizer, dataset, max_new_tokens=MAX_NEW_CODE, batch_size=16,
              max_prompt=100000, strip_prompt=None, workers=8, timeout=10.0, python=None,
              isolate=True, edits=(), device=None, generator=None):
    """Greedy pass@1: generate, truncate, execute against the tests (see the module docstring).

    strip_prompt: None, "newline" (r3b_eval2) or "whitespace" (r3b_eval3): what is removed
    from the end of each prompt before it is given to the model and executed.
    generator: replaces r3b_generate (same signature as kinds.generate_and_check's), e.g. a
    fake model in tests. With edits, generation runs through hooks.run (no stop criterion:
    all max_new_tokens are generated, then truncated the same way).
    One row per record: task_id (cond, k), completion, stopped, passed (= correct), message.

        s = pass_at_1(model, tok, load_benchmark("HumanEval.jsonl"))
        s.accuracy                      # pass@1
    """
    given = {None: lambda p: p, "newline": lambda p: p.rstrip("\n"),
             "whitespace": lambda p: p.rstrip()}[strip_prompt]
    if generator is None and edits:
        from .kinds import _default_generator as hooked
        generator = lambda m, t, ps, n, e, d: [t.decode(ids, skip_special_tokens=True)
                                                for ids in hooked(m, t, ps, n, e, d)]
    if generator is None:
        generator = lambda m, t, ps, n, e, d: r3b_generate(
            m, t, ps, n, batch_size, max_prompt, strip_prompt is not None, d)

    def check(record, completion):
        prompt = given(record.code)
        text, stopped = truncate_completion(completion, prompt)
        program = test_program(prompt, text, record.meta["test"], record.meta["entry_point"])
        return {"correct": None, "completion": text, "stopped": stopped, "program": program}

    scores = generate_and_check(model, tokenizer, dataset, lambda r: given(r.code), check,
                                max_new_tokens, edits=edits, batch_size=None, device=device,
                                generator=generator)
    table = scores.per_item
    if len(table):
        results = run_many(list(table["program"]), workers, timeout, python=python,
                           isolate=isolate)
        table["correct"] = [ok for ok, _ in results]
        table["message"] = [msg[-120:] for _, msg in results]
        table.drop(columns=["program"], inplace=True)
    by_cond = table.groupby("cond")["correct"].mean().to_dict() if "cond" in table else {}
    scores.metrics.update(pass_at_1=scores.accuracy, by_condition=by_cond)
    return scores


def humaneval(model, tokenizer, path, rename=None, limit=None, **kwargs):
    """HumanEval pass@1 (greedy) from a local HumanEval.jsonl; rename = a name policy for the
    prompts' variables (rename_prompt). kwargs go to pass_at_1.

        s = humaneval(model, tok, "data/HumanEval.jsonl")
    """
    problems = load_benchmark(path, limit)
    if rename is not None:
        problems = problems.map(lambda r: rename_prompt(r, rename))
    return pass_at_1(model, tokenizer, problems, **kwargs)


def mbpp(model, tokenizer, path, rename=None, limit=None, **kwargs):
    """MBPP pass@1 (greedy) from ReCode's mbpp_wtest.jsonl; see humaneval."""
    return humaneval(model, tokenizer, path, rename, limit, **kwargs)


# ============================================================================ gate G-E3
def r3b_family(model_path, config=None):
    """Model family as r3b_eval.py `family` (lines 20-29): qwen, sc2, sc158 or the model type."""
    if config is None and os.path.isdir(model_path):
        with open(os.path.join(model_path, "config.json")) as f:
            config = json.load(f)
    mt = (config or {}).get("model_type", "")
    if "Qwen" in model_path or mt.startswith("qwen"):
        return "qwen"
    if "starcoder2" in model_path or mt == "starcoder2":
        return "sc2"
    if mt == "gpt_bigcode":
        return "sc158"
    return mt or "unknown"


def r3b_benchmark(model_path, sets_dir, benches=("humaneval", "mbpp"), version=1, dtype=None,
                  batch_size=None, conds=None, device="cuda", workers=24, python=None):
    """One call reproducing r3b_eval{,2,3}.py on the R3 prompt sets (gate G-E3).

    version 1 = r3b_eval.py, 2 = r3b_eval2.py, 3 = r3b_eval3.py (prompt stripping for sc2 /
    sc158 models). dtype default: f32 for 158M GPT-BigCode, bf16 otherwise; batch default by
    family (qwen 48, sc2 24, sc158 64, Qwen2.5-Coder-1.5B 32, else 16), TF32 off, seed 0, as
    r3b_eval.py main. Returns {bench: Scores}; scores["by_condition"] = {cond: pass rate}, the
    numbers of results/R3/bench/summary/TAG.json.

        out = r3b_benchmark("Qwen/Qwen2.5-Coder-0.5B", "/path/results/R3/bench/sets")
        out["humaneval"]["by_condition"]["orig"]
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    fam = r3b_family(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    dtype = dtype or ("f32" if fam == "sc158" else "bf16")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype={"bf16": torch.bfloat16, "f32": torch.float32}[dtype]).to(device).eval()
    batch = batch_size or {"qwen": 48, "sc2": 24, "sc158": 64}.get(fam, 16)
    if "Qwen2.5-Coder-1.5B" in model_path:
        batch = batch_size or 32
    strip = {1: None, 2: "newline", 3: "whitespace"}[version] if fam in ("sc2", "sc158") else None
    max_prompt = CONTEXT_158M - MAX_NEW_CODE if fam == "sc158" else 100000
    return {bench: pass_at_1(model, tokenizer, r3b_rows(sets_dir, bench, conds), MAX_NEW_CODE,
                             batch, max_prompt, strip, workers, python=python, device=device)
            for bench in benches}

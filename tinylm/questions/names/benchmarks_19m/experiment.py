"""How do Zakaria's three ~19M small models (StarCoder, Llama, GPT-NeoX) score on their 7 benchmarks?

Their benchmark suite (run.py benchmark prepare / evaluate, docs/benchmarks.md):
CodeXGLUE py150 line completion, ClozeTest all and maxmin, BIFI repair, ManyTypes4Py type
prediction, CRUXEval input and output prediction; each model evaluated directly on every
prepared TEST example (ManyTypes4Py: on a reduced setting). See README.md.
"""
import hashlib
import itertools
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runner  # noqa: E402
from tinylm import cli, profile  # noqa: E402

MODELS = ["starcoder-small-s2", "llama-small-s2", "gpt_neox-small-s2"]
BENCHMARKS = ["codexglue_py150", "codexglue_cloze_all", "codexglue_cloze_maxmin", "bifi",
              "manytypes4py", "cruxeval_input", "cruxeval_output"]
# BIFI: a program and the 64 new tokens need up to 411 positions, and a prompt that does not fit is an error.
EVALUATE = {"bifi": ["--max-new-tokens", "64"],
            "cruxeval_input": ["--samples", "5", "--temperature", "0.2", "--max-new-tokens", "64"],
            "cruxeval_output": ["--samples", "5", "--temperature", "0.2", "--max-new-tokens", "64"]}


CONTEXT = 320        # the length these models were trained on (the evaluator's default is 1,024)
TYPES, TYPE_LENGTH, TYPE_ITEMS = 1000, 200, 10_000


def ranked_types(data):
    """ManyTypes4Py with the 1,000 most frequent training types and 10,000 evenly spaced test items.

    The full protocol ranks 46,786 types (one of 279,578 characters) for each of 154,635 items:
    weeks for one model. Types longer than 200 characters (0.5% of the training labels) are left
    out, because the longest do not fit in the context. An item whose type is not among the 1,000 stays in and counts as wrong.
    """
    out = data.parent / f"{data.name}_top{TYPES}_n{TYPE_ITEMS}"
    if (out / "manifest.json").exists():
        return out
    work = Path(tempfile.mkdtemp(dir=data.parent))
    meta = json.loads((data / "manifest.json").read_text())
    counts = json.loads((data / "type_train_counts.json").read_text())
    short = sorted(t for t in counts if len(t) <= TYPE_LENGTH)
    types = sorted(short, key=counts.get, reverse=True)[:TYPES]
    (work / "type_vocabulary.json").write_text(json.dumps(sorted(types)))
    step = max(1, meta["splits"]["test"]["count"] // TYPE_ITEMS)
    with open(data / "test.jsonl") as rows:
        kept = list(itertools.islice(rows, 0, step * TYPE_ITEMS, step))
    (work / "test.jsonl").write_text("".join(kept))
    digest = lambda name: hashlib.sha256((work / name).read_bytes()).hexdigest()  # noqa: E731
    meta.update(subset=True, sampling=f"every {step}th test item", type_vocabulary_sha256=digest("type_vocabulary.json"),
                splits={"test": {"count": len(kept), "sha256": digest("test.jsonl")}})
    (work / "manifest.json").write_text(json.dumps(meta, indent=2))
    try:
        work.rename(out)
    except OSError:                                     # another cell prepared it first
        shutil.rmtree(work)
    return out

# PY150 scores every token of 50,000 files and is CPU-bound at batch 2; batch 32 gives the same predictions
# (checked on 150 files) in about half the time.
BATCH = {"codexglue_py150": "32"}

def run(model, benchmark):
    prepared = runner.work() / "benchmarks" / ("data_smoke" if profile.smoke() else "data") / benchmark
    data = prepared / "data" / benchmark
    if not (data / "manifest.json").exists():           # written last: without it, preparation did not finish
        shutil.rmtree(data, ignore_errors=True)
        # In --smoke, from the few local rows of the fixture: never a download.
        source = ["--source", runner.work() / "datasets/bench-src" / benchmark] if profile.smoke() else []
        # The BIFI site is not reachable from every network: use a local copy of data_minimal.zip when there is one.
        local = runner.work() / "datasets/bench-src/bifi_data_minimal.zip"
        if benchmark == "bifi" and not source and local.exists():
            source = ["--source", local, "--test-only"]
        runner.cli("benchmark", "prepare", "--benchmark", benchmark, "--run", prepared, *source, name="prepare")
    if benchmark == "manytypes4py":
        data = ranked_types(data)
    small = ["--limit", "4", "--max-new-tokens", "8", "--batch", "2", "--max-len", "256"] if profile.smoke() else ["--batch", BATCH.get(benchmark, "2")]
    extra = [] if profile.smoke() else EVALUATE.get(benchmark, ["--max-new-tokens", "64", "--max-len", CONTEXT])
    device = "cpu" if benchmark == "bifi" else runner.device()      # BIFI runs one program at a time: a GPU would be idle
    out = runner.cli("benchmark", "evaluate", "--data", data,
                      "--model", runner.model_source(model), "--device", device,
                      "--run", "out", *small, *extra, name="evaluate").folder / "out"
    metrics = json.loads((out / "results/metrics.json").read_text())
    runner.save_flat("metrics.csv", metrics, model=model, benchmark=benchmark, arch=runner.MODELS[model]["arch"])


def summarize():
    table = runner.read_all(["metrics.csv"])
    runner.save_all_numbers(table, index=("benchmark", "model", "arch"))
    numeric = table[table.value.apply(runner._is_float)].astype({"value": float})
    print(numeric.pivot_table(index=["benchmark", "metric"], columns="model", values="value", aggfunc="first")
          .head(80).to_string())


if __name__ == "__main__":
    cli(run, grid=dict(model=MODELS, benchmark=BENCHMARKS), summarize=summarize,
        resources=dict(gpus=1, hours=4, cpus=8, memory="32G"))

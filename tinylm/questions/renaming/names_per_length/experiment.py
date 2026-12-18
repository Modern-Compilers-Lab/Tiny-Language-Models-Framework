"""Which property of the training names makes a tracing model robust to unseen names?

TinyPy corpora in which every name of length L is redrawn per program from N names; controls for
occurrences (half the steps), arrangement (blocks of programs) and name lengths. Read: share of name
endings predicted correctly on programs renamed with unseen names. See README.md.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stored_tinypy as st  # noqa: E402
from tinylm import cli, profile, results  # noqa: E402

NAMES = {"ns10": 10, "ns30": 30, "ns100": 100, "ns300": 300, "ns1k": 1000, "ns10k": 10000}
CONTROLS = ["nsblk100", "mixA", "mixB", "short3", "short10"]
SEEDS = ["", "_s2", "_s3"]                                     # suffix of runs 1, 2, 3
RUNS = ([n + s for n in [*NAMES, *CONTROLS] for s in SEEDS]
        + [f"{n}{s}_half" for n in ("ns10", "ns100") for s in SEEDS])
SEEN = ["ns10", "ns10_s2", "ns10_s3", "ns100", "ns100_s2", "ns100_s3"]   # also read with known names
N_TEST = 2048


def run(model, source):
    if not st.available():
        return
    data = st.work() / f"data_p{model.removesuffix('_half')}"
    n = 16 if profile.smoke() else N_TEST
    if source == "stored":
        entry = st.find_stored(model, "bylen_*.json")
        seen = st.stored_json("seenname.json")[model] if model in SEEN else None
    else:
        with st.checkpoints(model) as [ckpt]:
            entry = st.score("interp.py", "bylen", "--ckpt", ckpt, "--data", data, "--name", model, "--n", n)[model]
            seen = None
            if model in SEEN:
                seen = st.score("seenname.py", "--ckpt", ckpt, "--data", data, "--pool", data / "namesets.json",
                                "--name", model, "--n", min(n, 1024))[model]
    base, seed, half = split(model)
    key = dict(model=model, cell=base, N=NAMES.get(base), seed=seed, half=half, source=source)
    for programs, name in (("original", "id"), ("unseen names", "rvs")):
        values = entry["sets"][name]
        for length, accuracy in values["bylen"]["acc"].items():
            results.add("endings.csv", **key, programs=programs, length=int(length), accuracy=accuracy)
    for programs, values in (seen or {}).items():
        if isinstance(values, dict):
            results.add("whole_trace.csv", **key, programs=programs, trace=values["trace"])


def split(model):
    """("ns10", 2, True) for ns10_s2_half."""
    half = model.endswith("_half")
    base, _, seed = model.removesuffix("_half").partition("_s")
    return base, int(seed or 1), half


def summarize():
    which = "smoke" if profile.smoke() else "latest"
    d = results.read("endings.csv", which=which)
    d = d[(d.programs == "unseen names") & d.length.between(2, 5)]
    per_run = d.groupby(["source", "cell", "half", "seed"]).accuracy.mean().reset_index()
    dose = (per_run[~per_run.half].groupby(["source", "cell"]).accuracy.agg(["mean", "min", "max", "size"]).reset_index())
    results.save("endings_per_cell.csv", dose)
    lengths = d[~d.half].groupby(["source", "cell", "length"]).accuracy.mean().unstack().add_prefix("L").reset_index()
    results.save("endings_by_length.csv", lengths)

    wide = per_run.assign(key=per_run.cell + per_run.half.map({True: "_half", False: ""})).pivot_table(
        index=["source", "seed"], columns="key", values="accuracy")
    changes = {}
    for name, (a, b) in {"half steps, 10 names": ("ns10_half", "ns10"), "half steps, 100 names": ("ns100_half", "ns100"),
                         "blocks, 100 names": ("nsblk100", "ns100")}.items():
        if {a, b} <= set(wide):
            changes[name] = wide[a] - wide[b]
    if changes:
        results.save("controls.csv", pd.DataFrame(changes).rename_axis(columns="control").stack().rename("change").reset_index())
    traces = results.read("whole_trace.csv", which=which)
    traces = traces.groupby(["source", "cell", "programs"]).trace.agg(["mean", "min", "max"]).reset_index()
    results.save("known_names.csv", traces)
    print(dose.to_string(), lengths.to_string(), traces.to_string(), sep="\n\n")


if __name__ == "__main__":
    cli(run, grid=dict(model=RUNS, source=st.SOURCES), summarize=summarize,
        resources=dict(gpus=1, hours=1, cpus=4, memory="24G"))

"""Do few training names cause wrong copies, wrong choices, or both, when a model writes code?

TinyPy models trained on programs without traces. Every error at a later use of a renamed variable
is located: first letter, or after a correct first letter (a copy error); first-letter errors are
then split by what the model writes instead. See README.md.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stored_tinypy as st  # noqa: E402
from tinylm import cli, profile, results  # noqa: E402

NAMES = {"ns10": 10, "ns100": 100, "ns300": 300, "ns1k": 1000, "ns10k": 10000}
MODELS = [*NAMES, "ns1k_3ep", "trace_C", "trace_D"]            # 3ep: three passes; trace_*: tracing pair 1
WRITTEN_INSTEAD = ["p0.1", "p70", "trace_C", "trace_D"]        # models of the first-letter split
SEEDS, CONTEXT, RENAMINGS = [1, 2, 3], [0, 2], [1, 2, 3, 4, 5]


def files(model, seed):
    """(checkpoint, data folder) of one run; archive names differ between the early and later runs."""
    suffix = "" if seed == 1 else f"_s{seed}"
    if model.startswith("trace_"):
        side = {"trace_C": "p0.1s", "trace_D": "p10s"}[model]
        return f"ck/ckpt_{side}{suffix}_dv.pth", "data_p0.1s"
    if model in ("ns100", "ns300"):
        suffix = f"_s{seed}"
    return f"co_{model}{suffix}", f"data_pco_{model.removesuffix('_3ep')}"


def run(model, seed, source):
    if not st.available():
        return
    ckpt, data = files(model, seed)
    n = 32 if profile.smoke() else 2048
    with st.checkpoints(*([ckpt] if source == "rescore" else [])) as restored:
        common = [] if source == "stored" else ["--ckpt", restored[0], "--data", st.work() / data, "--n", n]
        for context in CONTEXT:
            key = dict(model=model, N=NAMES.get(model), seed=seed, context=context, source=source)
            if model in MODELS:
                r = stored_position(model, seed, context) if source == "stored" else st.score(
                    "codepos.py", *common, "--context-progs", context, "--name", "x", name=f"position_ctx{context}")["x"]
                if r is not None:
                    results.add("positions.csv", **key, correct_before=r["n_correct_original"],
                                **{k: r["counts"][k] for k in ("first", "inner", "end")})
            if model in WRITTEN_INSTEAD:
                for v in RENAMINGS[:1] if profile.smoke() else RENAMINGS:
                    r = (st.stored_json("choicesrc2.json")[f"{'' if model.startswith('trace') else 'co_'}{model}_s{seed}_ctx{context}_rv{v}"]
                         if source == "stored" else
                         st.score("choicesrc.py", *common, "--context-progs", context, "--rv-seed", v, "--name", "x",
                                  name=f"written_ctx{context}_rv{v}")["x"])
                    results.add("written_instead.csv", **key, renaming=v, correct_before=r["n_correct_original"], **r["choice"])


def stored_position(model, seed, context):
    if model == "ns1k_3ep":
        suffix = "" if seed == 1 else f"_s{seed}"
        return st.stored_json(f"codepos_pm5{suffix}.json")[f"ns1k_3ep{suffix}_ctx{context}"]
    first = st.stored_json("codepos_ctx2.json" if context else "codepos.json")
    if model.startswith("trace_"):
        return first.get(model + ("" if seed == 1 else f"_s{seed}"))
    return st.stored_json("codepos_seeds.json").get(f"co_{model}_s{seed}_ctx{context}") or first.get(f"co_{model}")


def summarize():
    which = "smoke" if profile.smoke() else "latest"
    d = results.read("positions.csv", which=which)
    d["first_letter"] = (1000 * d["first"] / d.correct_before).round()
    d["copy"] = (1000 * (d.inner + d.end) / d.correct_before).round()
    d["share_first"] = d["first"] / (d["first"] + d.inner + d.end)
    table = d.groupby(["source", "model", "context"]).agg(
        first_letter=("first_letter", "mean"), copy=("copy", "mean"), share_first_min=("share_first", "min"),
        share_first_max=("share_first", "max"), runs=("seed", "nunique")).reset_index()
    results.save("errors_per_1000.csv", table)

    w = results.read("written_instead.csv", which=which)
    classes = ["cur", "ctx", "orig", "later", "letter", "nonname"]
    per_run = w.groupby(["source", "model", "context", "seed"])[[*classes, "correct_before"]].sum()
    rates = per_run[classes].mul(1000).div(per_run.correct_before, axis=0)
    written = rates.groupby(["source", "model", "context"]).mean().reset_index().rename(
        columns=dict(cur="visible_variable", letter="other_letter", nonname="not_a_name"))
    results.save("written_instead_per_1000.csv", written)
    print(table.to_string(), written.to_string(), sep="\n\n")


if __name__ == "__main__":
    cli(run, grid=dict(model=[*MODELS, "p0.1", "p70"], seed=SEEDS, source=st.SOURCES), summarize=summarize,
        resources=dict(gpus=1, hours=2, cpus=4, memory="24G"))

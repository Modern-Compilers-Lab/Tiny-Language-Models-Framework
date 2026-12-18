"""Does a larger model cope better with unseen names when its training names are few?

TinyPy tracing models of 5.6M, 21M and 84M parameters, same budget, trained on names covering 0.1%
or 10% of the name space. Read: share of name endings predicted correctly on unseen names. See README.md.
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stored_tinypy as st  # noqa: E402
from tinylm import cli, profile, results  # noqa: E402

COVERAGE = {"0.1%": "p0.1s", "10%": "p10s"}
SIZES = {"5.6M": "szS", "21M": "szM", "84M": "szXL"}
SEEDS = [1, 2, 3]


def run(coverage, size, seed, source):
    if not st.available():
        return
    coverage = coverage if coverage.endswith("%") else coverage + "%"
    name = COVERAGE[coverage].removeprefix("p") + ("" if seed == 1 else f"_s{seed}") + "_" + SIZES[size]
    if source == "stored":                                     # gen.json inside the run's archive
        folder = f"ckpt_p{name}"
        text = subprocess.run(f"zstd -dc {st.work() / folder}.tar.zst | tar -x -O {folder}/gen.json",
                              shell=True, check=True, capture_output=True, text=True).stdout
        scores = json.loads(text)
    else:
        small = ["--n", "16"] if profile.smoke() else []
        with st.checkpoints(name) as [ckpt]:
            scores = st.score("generality.py", "eval", "--ckpt", ckpt.parent, "--last_only", *small)
    last = scores[max(scores, key=lambda k: float(k.split("_")[1].removesuffix(".pth")))]
    results.add("endings.csv", coverage=coverage, size=size, seed=seed, source=source,
                parameters=last["params"], unseen_names=last["rvs"]["end"], original=last["id"]["end"])


def summarize():
    d = results.read("endings.csv", which="smoke" if profile.smoke() else "latest")
    wide = d.pivot_table(index=["source", "coverage", "size"], columns="seed", values="unseen_names").add_prefix("seed_")
    wide["mean"] = wide.mean(axis=1)
    results.save("model_size.csv", wide.reset_index())
    print(wide.round(3).to_string())


if __name__ == "__main__":
    cli(run, grid=dict(coverage=[c.removesuffix("%") for c in COVERAGE], size=list(SIZES), seed=SEEDS, source=st.SOURCES),
        summarize=summarize, resources=dict(gpus=1, hours=1, cpus=4, memory="24G"))

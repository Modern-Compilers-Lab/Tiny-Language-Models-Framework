"""How diverse are the variable names in the training data and in real code? (TinyLM Sec. "Variable-name
diversity"; ICLR Sec. 4.1)

D_L = distinct names of length L / 26^L. Measured on the TinyLM sweep datasets (is the "80%" run
really 70%?) and on CodeSearchNet (is real-code diversity below 0.1% for L >= 4?). See README.md.
"""
import ast
import gzip
import json
import re

from codelab import cli, profile, results
from codelab.data import names, tinypy
from codelab.data.tinypy import legacy as generators

DATASETS = ["q0.1", "q1", "q10", "q20", "q40", "q80", "codesearchnet_python"]
N_PROGRAMS = 24_000_000          # one TinyLM training set (24M programs)
N_FUNCTIONS = None               # CodeSearchNet: all functions of the split (None) or the first N
CSN_SPLIT = "train"
LENGTHS = range(1, 7)


def run(dataset):
    if dataset.startswith("q"):
        tinypy_sweep(float(dataset[1:]))
    else:
        codesearchnet(dataset.split("_", 1)[1])


def tinypy_sweep(level):
    """Regenerate the training set with Ibrahim's generator and count its names (and the
    generator's own 'saturation' numbers); also read his stats.txt when it is reachable."""
    if profile.smoke():
        q = max(level / 100, 0.01)              # native: q = 0.1% has under 1 name of length 2
        data = tinypy.generate("alpha", n=24, seed=1, names=names.coverage(q, seed=0))
        report = {}
    else:
        data = generators.generate_rq(N_PROGRAMS, rarity=level / 100)
        report = generators.rq_saturation_report(data)
    for L, d in tinypy.measured_diversity(data, LENGTHS).items():
        results.add("diversity.csv", dataset=f"q{level:g}", requested=level / 100, length=L,
                    **d, **{k: v for k, v in report.items() if L == 5})
    stats = profile.path("ibrahim_datasets") / f"data_{level:g}_p" / "stats.txt"
    if stats.exists():
        (results.folder() / f"stats_q{level:g}.txt").write_text(stats.read_text())


def identifiers(code):
    """Variable and parameter names of one Python function (assigned or bound names)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    found = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    found |= {a.arg for a in ast.walk(tree) if isinstance(a, ast.arg)}
    return found


def functions(language):
    """CodeSearchNet functions from the original release (`{language}/final/jsonl/{split}/*.jsonl.gz`)."""
    if profile.smoke():
        yield from ["def add(a, b):\n    total = a + b\n    return total\n",
                    "def f(item, idx):\n    name = item[idx]\n    return name\n"]
        return
    root = profile.path("codesearchnet") / language / "final" / "jsonl" / CSN_SPLIT
    count = 0
    for path in sorted(root.glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                yield json.loads(line)["code"]
                count += 1
                if N_FUNCTIONS and count >= N_FUNCTIONS:
                    return


def codesearchnet(language):
    seen = {L: set() for L in LENGTHS}
    lowercase = re.compile(r"[a-z]+")
    n = 0
    for code in functions(language):
        n += 1
        for name in identifiers(code):
            if lowercase.fullmatch(name) and len(name) in seen:
                seen[len(name)].add(name)
    for L, found in seen.items():
        results.add("diversity.csv", dataset=f"codesearchnet_{language}", functions=n, length=L,
                    distinct=len(found), space=26 ** L, coverage=len(found) / 26 ** L)


def summarize():
    d = results.read("diversity.csv", which="smoke" if profile.smoke() else "latest")
    table = d.pivot_table(index="dataset", columns="length", values="coverage")
    table.columns = [f"D_{c}" for c in table.columns]
    results.save("name_diversity.csv", table.reset_index())
    print((100 * table).round(4).to_string())


if __name__ == "__main__":
    cli(run, grid=dict(dataset=DATASETS), summarize=summarize, resources=dict(cpus=64, hours=6))

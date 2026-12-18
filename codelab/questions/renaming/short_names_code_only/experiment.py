"""Is the name-ending error caused by the few distinct short names in low-diversity data? (ICLR Table 10)

TinyTracer-shaped models trained on TinyPy programs without traces, in four arms that change only
the 2- and 3-letter names; for each name length, the share of renaming errors that start at the
name ending. See README.md.
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from codelab import cli, models, profile, results, train
from codelab.data import tinypy
from codelab.data.tinypy import legacy as generators
from codelab.data.tokenizers import tinypy as tinypy_tokenizer
from codelab.data.transforms import rename, rename_all
from codelab.store import stored

sys.path.insert(0, str(Path(__file__).parent))
from ending_rate import Redraw, ending_rates, names_by_length, random_names  # noqa: E402

ARMS = {                 # training programs, and how their 2- and 3-letter names are redrawn
    # (keys without "%": argparse help strings cannot contain it)
    "p0.5": dict(pct=0.5, short=None),                         # 3 / 87 short names
    "p0.5_short166": dict(pct=0.5, short=(166, 1750)),        # uniform over N names: the data's
    "p0.5_short607": dict(pct=0.5, short=(607, 15766)),      # own short names, then random ones
    "p70_short05": dict(pct=70, short="usage"),           # the 0.5% names, by usage (K70)
}
SEEDS = [1, 2]                 # the printed rows: 2 runs, except 166/1,750 (1 run)
N_TRAIN = 24_000_000           # programs per arm: the printed runs trained one pass over 23,988,016
                               # programs (1.77B tokens, 6,750 steps; cross_D166x1750/meta.json, train.log).
                               # 4M (before 17 Dec) is about 1/6 of that.
N_TEST, HOLD = 2048, (68, 1758)  # as the printed scorer: 2,048 test programs, 68 / 1,758 held-out
                                 # 2- / 3-letter strings (shortcov_*/hold.json); 676 - 68 = 608 >= 607
COUNT_PROGRAMS = 24_000_000    # Aziz's 0.5% training set, for the "3 / 87 / 2,276 / 59,047" counts
TOK = tinypy_tokenizer(2)


def run(arm, seed):
    if arm == "counts":                 # data property: one cell is enough
        return name_counts() if seed == SEEDS[0] else None
    n = 64 if profile.smoke() else N_TRAIN
    if arm.startswith("data-"):         # CPU step: the arm's training data (seed-independent)
        return arm_data(arm.removeprefix("data-"), n) if seed == SEEDS[0] else None
    if seed == 2 and arm == "p0.5_short166":
        print("the printed 166/1,750 row is a single run (seed 1)")
    base_names, hold, seen = _load_names(arm_data(arm, n))
    folder = trained_arm(arm, seed, n)
    model = models.load(sorted(folder.glob("snap*/"))[-1])[0].eval()
    test = programs(0.5, 8 if profile.smoke() else N_TEST, seed=909091)
    renamed = rename_all(test, Redraw(test_pools(seen, hold), seed=564))
    rows = ending_rates(model, TOK, list(test), list(renamed), list(test)[::-1])
    results.save("occurrences.csv.gz", pd.DataFrame(rows).assign(arm=arm, seed=seed))
    for L, counter in sorted(seen.items()):
        results.add("arm_names.csv", arm=arm, seed=seed, length=L, distinct=len(counter))


@stored("tokens", version=2)          # 2: HOLD (68, 1758), not part of the key
def arm_data(arm, n, out=None):
    """CPU step: the arm's code-only token stream and the names it uses; no GPU needed.

    The programs are generated once here (hours of CPU at N_TRAIN), so the GPU cells only train
    and score. Same programs, names and stream as computing them inside each cell.
    """
    if ARMS[arm]["pct"] == 0.5:
        base_data = _checked(programs(0.5, n), n)
        base = names_by_length(base_data)                                   # the 0.5% short names
        hold = {L: random_names(L, k, set(base.get(L, ())), random.Random(L)) for L, k in zip((2, 3), HOLD)}
    else:
        # A second 4M generation in the same process returned 0 programs (16 Dec, twice; one
        # generation per process works), so other arms take the base names and held-out names
        # from the stored p0.5 step: the same values this function computes there.
        base_data = None
        base, hold, _ = _load_names(arm_data("p0.5", n))
    spec = ARMS[arm]
    data = base_data if base_data is not None else _checked(programs(spec["pct"], n), n)
    policy = arm_policy(arm, base, hold)
    seen = {}

    def texts():      # one renamed program at a time: a renamed copy of 4M programs ran out of
        for record in data:            # memory at 104 GB (17 Dec); same order, same policy state
            if policy is not None:
                record = rename(record, policy)
            for name in {s.name for s in record.spans_of("variable")}:
                seen.setdefault(len(name), Counter())[name] += 1
            yield tinypy.to_text(record, "code")

    stream = train.pack(texts(), TOK, out / "tokens", eos_token_id=None, vocab_size=52)
    documents = json.loads((out / "tokens" / "header.json").read_text())["documents"]
    if documents != n:
        raise RuntimeError(f"packed {documents} programs, expected {n}")
    del stream
    names = dict(base=base, hold=hold, seen=seen)
    (out / "names.json").write_text(json.dumps(names))
    return out


def _load_names(folder):
    """(base names, held-out test names, names seen in training) of an arm_data folder."""
    d = json.loads((folder / "names.json").read_text())
    counters = lambda by_length: {int(L): Counter(c) for L, c in by_length.items()}  # noqa: E731
    return counters(d["base"]), {int(L): v for L, v in d["hold"].items()}, counters(d["seen"])


def programs(pct, n, seed=454647):
    return generators.generate_skeleton(n, seed=seed, pct=pct,
                                        num_processes=2 if profile.smoke() else 64)


def _checked(data, n):
    """Stop with the generator's log if it returned fewer programs than asked (16 Dec: the
    data-p0.5 cell packed an empty stream after 9.5 h)."""
    if len(data) != n:
        log = "\n".join((getattr(data, "meta", None) or {}).get("log", [])[-10:])
        raise RuntimeError(f"generator returned {len(data)} programs, expected {n}; log tail:\n{log}")
    return data


def arm_programs(arm, n, base_names, hold, base_data=None):
    """The arm's training programs as a Dataset (arm_data streams the same programs)."""
    spec = ARMS[arm]
    # same seed and pct give the same programs, so the 0.5% arms reuse the base set (one
    # generation instead of two)
    data = base_data if base_data is not None and spec["pct"] == 0.5 else programs(spec["pct"], n)
    policy = arm_policy(arm, base_names, hold)
    return data if policy is None else rename_all(data, policy)


def arm_policy(arm, base_names, hold):
    """How the arm redraws its 2- and 3-letter names (None: the programs as generated)."""
    spec = ARMS[arm]
    if spec["short"] is None:
        return None
    if spec["short"] == "usage":
        pools = {L: (list(c), list(c.values())) for L, c in base_names.items() if L in (2, 3)}
    else:
        rng = random.Random(0)
        pools = {}
        for L, size in zip((2, 3), spec["short"]):
            own = list(base_names.get(L, ()))
            fill = random_names(L, max(0, size - len(own)), set(own) | set(hold[L]), rng)
            pools[L] = (own + fill, [1] * (len(own) + len(fill)))
    return Redraw(pools, seed=0)


def test_pools(seen, hold):
    """Fresh names of the same length: held-out strings for 2-3 letters, never-seen strings above."""
    rng = random.Random(1)
    pools = {L: (hold[L], [1] * len(hold[L])) for L in (2, 3)}
    for L in (4, 5):
        fresh = random_names(L, 500, set(seen.get(L, ())), rng)
        pools[L] = (fresh, [1] * len(fresh))
    return pools


@stored("models", version=1)
def trained_arm(arm, seed, n, out=None):
    """One code-only model: the arm's programs (code only, blank-line separated), one pass."""
    smoke = profile.smoke()
    stream = train.TokenStream(arm_data(arm, n) / "tokens")
    recipe = train.TINYTRACER.but(seed=seed, snapshots=1)
    sizes = {}
    if smoke:
        recipe = recipe.but(context=64, batch_sequences=8, micro_batch=8, total_steps=2, epochs=None,
                            precision="fp32", distributed="none")
        sizes = dict(n_layer=2, n_head=4, n_embd=32)
    train.train(models.new("tinytracer-21m", vocab_size=52, seed=seed, **sizes), recipe, {"main": stream}, out)
    return out


def name_counts():
    data = programs(0.5, 64 if profile.smoke() else COUNT_PROGRAMS)
    for L, counter in sorted(names_by_length(data).items()):
        results.add("arm_names.csv", arm="counts", seed=0, length=L, distinct=len(counter))


def summarize():
    which = "smoke" if profile.smoke() else "latest"
    d = results.read("occurrences.csv.gz", which=which)
    # The printed rate (shortcov_analyze.py): among occurrences correct on the original program,
    # the share whose renamed version fails at the ending (loc 3). Not the share of endings among
    # renaming-induced errors (before 17 Dec), which gives e.g. .76 instead of .54 on the stored 0.5% s1.
    correct = d[d.loc_original == 0]
    per_seed = (correct.assign(ending=correct.loc_renamed == 3)
                .groupby(["arm", "seed", "length"]).ending.agg(["mean", "size"]).reset_index())
    results.save("ending_rate_per_seed.csv", per_seed)
    table = per_seed.pivot_table(index="arm", columns="length", values="mean")   # mean over seeds
    table.columns = [f"ending_L{c}" for c in table.columns]
    names = results.read("arm_names.csv", which=which)
    counts = names.pivot_table(index="arm", columns="length", values="distinct", aggfunc="first")
    counts.columns = [f"names_L{c}" for c in counts.columns]
    table = counts.join(table, how="outer").reset_index()
    results.save("table10_short_names.csv", table)
    print(table.to_string())


if __name__ == "__main__":
    cli(run, grid=dict(arm=list(ARMS) + ["counts"] + [f"data-{a}" for a in ARMS], seed=SEEDS), summarize=summarize,
        # gpus=1: each cell first builds its 4M-program sets on the CPU (~3+ h, single core for the
        # Record parsing), so 4 GPUs would sit idle. The 2 h limit timed out in data prep (16 Dec).
        resources=dict(gpus=1, hours=10, cpus=32, memory="240G"))

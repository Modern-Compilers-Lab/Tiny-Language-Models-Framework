"""Where does the repair that diverse names bring live inside a tracing model?

Two models with the same initial weights, one continued on diverse names (D), one on its own
low-diversity data (C). One quantity at a time is taken from D and put into C; read: the share of
the gap D - C on renamed programs that it recovers. Three pairs, three seeds. See README.md.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stored_tinypy as st  # noqa: E402
from tinylm import cli, profile, results  # noqa: E402

# pair: (D run, C run, data folder, prefix of the stored files, metric read in the paper)
PAIRS = {1: ("ck/ckpt_p10s{s}_dv.pth", "ck/ckpt_p0.1s{s}_dv.pth", "data_p0.1s", "{m}_p0.1s{s}.json", "trace"),
         2: ("m1e_D2_s{n}", "m1e_C2_s{n}", "data_pns10", "pm1e_{m}_s{n}.json", "name"),
         3: ("m1f_D3_s{n}", "m1f_C3_s{n}", "data_pns10", "pm1f_{m}_s{n}.json", "name")}
SEEDS = [1, 2, 3]
PARTS = ["crossmed", "crossattn", "crossw", "crossres2", "crossnec"]   # heads, pattern/values, weights, residual, necessity


def run(pair, seed, source):
    if not st.available():
        return
    d, c, data, pattern, _ = PAIRS[pair]
    fill = dict(s="" if seed == 1 else f"_s{seed}", n=seed)
    if source == "stored":
        out = {}
        for part in PARTS:
            name = f"pm1g_p{pair}_s{seed}.json" if part == "crossnec" else pattern.format(m=part, **fill)
            if (st.work() / "original_runs" / name).exists():               # pattern/values were stored for pair 1 only
                out[part] = st.stored_json(name)
    else:
        if profile.smoke() and seed != 1:
            raise profile.MissingAsset("the quick check scores one seed per pair")
        small = ["--n", "8", "--batch", "8"] if profile.smoke() else []
        draws = ["--n-random", "1"] if profile.smoke() else []
        with st.checkpoints(d.format(**fill), c.format(**fill)) as [D, C]:
            common = ["--d", D, "--c", C, "--data", st.work() / data, *small]
            ranked = results.folder() / "crossmed.json"            # the head ranking the next scripts read
            out = {"crossmed": st.score("crossmed.py", *common, *draws)}
            out["crossattn"] = st.score("crossattn.py", *common, "--med", ranked)
            out["crossw"] = st.score("crossw.py", *common, *draws)
            out["crossres2"] = st.score("crossres.py", *common, env=dict(CROSSRES_SPLIT="1"), name="crossres2")
            out["crossnec"] = st.score("crossnec.py", *common, "--ref", ranked, *draws)
    for part, content in out.items():
        rows = [dict(pair=pair, seed=seed, source=source, part=part, direction=r["dir"], kind=r.get("kind"),
                     mode=r.get("mode"), k=r.get("k"), layer=r.get("layer"),
                     trace=r["share"]["trace"], name=r["share"]["name"])
                for r in content.get("sets", content.get("rows"))]
        results.save(f"{part}.csv", pd.DataFrame(rows))


def summarize():
    which = "smoke" if profile.smoke() else "latest"
    d = pd.concat([results.read(f"{p}.csv", which=which) for p in PARTS], ignore_index=True)
    d = d[d.direction == "D>C"]
    d["share"] = d.apply(lambda r: r[PAIRS[r.pair][4]], axis=1)
    def pick(part, label, **conditions):                           # random sets: mean over their draws
        rows = d[d.part == part]
        for column, value in conditions.items():
            rows = rows[rows[column] == value]
        return rows.groupby(["source", "pair", "seed"]).share.mean().reset_index().assign(exchanged=label)
    table = pd.concat([
        pick("crossmed", "head outputs, top 16", kind="top_heads", k=16),
        pick("crossmed", "head outputs, top 32", kind="top_heads", k=32),
        pick("crossmed", "head outputs, 16 random", kind="random_heads", k=16),
        pick("crossattn", "attention pattern only, top 16", mode="pattern", kind="top", k=16),
        pick("crossattn", "value vectors only, top 16", mode="value", kind="top", k=16),
        pick("crossw", "weights, top 16 heads", kind="top_heads", k=16),
        pick("crossw", "weights, all MLPs", kind="all_mlp"),
        pick("crossres2", "residual, layer 9, trace names", layer=9, kind="letters_trace"),
        pick("crossres2", "residual, layer 9, program names", layer=9, kind="letters_code"),
        pick("crossnec", "all heads", kind="all_heads"),
        pick("crossnec", "all heads but the top 32", kind="all_but_top", k=32),
        pick("crossnec", "all heads but 32 random", kind="all_but_random", k=32),
        pick("crossnec", "top 32 heads alone", kind="top", k=32)], ignore_index=True)
    wide = table.pivot_table(index=["source", "pair", "exchanged"], columns="seed", values="share").add_prefix("seed_")
    wide["mean"] = wide.mean(axis=1)
    results.save("share_recovered.csv", wide.reset_index())
    print(wide.round(3).to_string())


if __name__ == "__main__":
    cli(run, grid=dict(pair=list(PAIRS), seed=SEEDS, source=st.SOURCES), summarize=summarize,
        resources=dict(gpus=1, hours=2, cpus=4, memory="32G"))

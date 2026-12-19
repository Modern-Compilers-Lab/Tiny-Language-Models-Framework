"""StarCoder2-3B continued pre-training: identifier reproduction under seven renaming conditions (the R4
"views", at 3B). Native TinyLM scoring (code_tasks.idrep, gate G-E2 passed) of the items built
by the original r4_lib (views_ext/idrep_sc2.json), on the STORED models, model in bf16 as decmech.load_lm.
See README.md.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from tinylm import cli, models, profile, results
from tinylm.evaluate import code_tasks as C

ARMS = ["base", "plain", "halfvar", "quartervar"]
SEEDS = [1337, 1338, 1339]
CONDS = ["rand", "rand_tm", "nat", "nat_tm", "ph", "tv", "perm"]
NS = [1, 2, 4, 8]
TAGS = {"base": "sc2_3b", "plain": "sc2lr2_plain_s{seed}", "halfvar": "sc2lr2_halfvar_s{seed}",
        "quartervar": "sc2lr2q_quartervar_s{seed}"}


def tag(arm, seed):
    return TAGS[arm].format(seed=seed)


def _stored(arm, seed):
    r = profile.path("pretrained_results")
    return (r / "R4/idrep6/sc2_3b.npz") if arm == "base" else (r / "R3/cpt_v2/idrep6" / f"{tag(arm, seed)}.npz")


def _items():
    """r4_idrep.py's items: corpus of 2,000 functions, maps of views_ext/idrep_sc2.json."""
    os.environ["WHYSCALE_CACHE"] = str(profile.path("m158_eval_corpus"))     # r4_lib reads the corpus from here
    sys.path.insert(0, str(profile.path("pretrained_code")))
    import r4_lib as L
    from r4_lib import DM
    recs = L.load_corpus(2000)
    V = json.load(open(profile.path("pretrained_results") / "R4/views_ext/idrep_sc2.json"))
    out = {}
    all0 = [{"i": i, "views": {0: r["src"]}, "occ": {0: DM.occurrences(r["src"], r["src"], r["names"])},
             "names": r["names"], "maps": {0: {}}} for i, r in enumerate(recs)]
    out["orig"] = [x for x in all0 if x["occ"][0] is not None]
    for c in CONDS:
        maps = {int(i): {int(N): mp for N, mp in m.items()} for i, m in V[c]["maps"].items()}
        out[c] = L.realize(recs, maps)
    return out


def run(arm, seed):
    if arm == "base" and seed != SEEDS[0]:
        print("base model: one seed only")
        return
    import torch
    profile.require_gpu()
    path = "bigcode/starcoder2-3b" if arm == "base" else str(profile.path("pretrained_checkpoints") / tag(arm, seed))
    model, tok = models.load(path, dtype="bfloat16", device="cuda")      # decmech.load_lm: bf16 on CUDA
    model.eval()
    items = _items()
    ref = np.load(_stored(arm, seed))
    keys = [tuple(k) for k in ref["keys"]]
    pos = {k: n for n, k in enumerate(keys)}
    cells = [("orig", 0)] + [(c, N) for c in CONDS for N in NS]
    limit = 40 if profile.smoke() else None
    for c, N in cells:
        its = items[c][:limit] if limit else items[c]
        s = C.idrep(model, tok, C.records_from_curve_views(its, N), max_len=320, batch_size=16, device="cuda")
        mine = np.full(len(keys), -1, np.int8)
        for f, oi, ok in zip(s.per_item["function"], s.per_item["occurrence_index"], s.per_item["correct"]):
            mine[pos[(int(f), int(oi))]] = int(bool(ok))
        st = ref[f"ok_{c}_N{N}"]
        if limit:
            fn = {int(x["i"]) for x in its}
            sel = np.array([k[0] in fn for k in keys])
            st, mine = st[sel], mine[sel]
        results.add("views.csv", arm=arm, seed=seed, cond=c, N=N, correct=int((mine == 1).sum()),
                    n=int((mine >= 0).sum()), stored_correct=int((st == 1).sum()), stored_n=int((st >= 0).sum()),
                    items_differ=int((mine != st).sum()), torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
        print(arm, seed, c, N, "correct", int((mine == 1).sum()), "stored", int((st == 1).sum()),
              "differ", int((mine != st).sum()), flush=True)


def summarize():
    t = results.read("views.csv", which="smoke" if profile.smoke() else "latest")
    t["accuracy"] = t["correct"] / t["n"]
    results.save("check_against_stored.csv", t.groupby(["arm", "seed"])[["items_differ"]].sum().reset_index())
    summary = t.groupby(["arm", "cond", "N"])["accuracy"].agg(["mean", "std", "count"]).reset_index()
    results.save("summary.csv", summary)
    print(t.groupby(["arm", "seed"])[["items_differ"]].sum().to_string())


if __name__ == "__main__":
    cli(run, grid=dict(arm=ARMS, seed=SEEDS), summarize=summarize,
        resources=dict(gpus=1, hours=1, cpus=8, memory="64G"))

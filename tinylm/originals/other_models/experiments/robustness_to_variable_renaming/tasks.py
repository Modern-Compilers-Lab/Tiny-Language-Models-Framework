"""The three robustness tasks of Section 4.5 (Figure 6, Table 4, Figure 16).

Identifier reproduction (idrep), misuse localization and ClozeTest (bench).
"""

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

import env
from adapter import load_model, resolve_checkpoint
from run import Tee, checkpoint_hashes, configure, digest

NS = (1, 2, 4, 8)
TASKS = ("idreproduction", "vmloc_localization", "cloze_all")
TITLES = {
    "idreproduction": "Identifier reproduction",
    "vmloc_localization": "Variable-misuse localization",
    "cloze_all": "Cloze test",
}


def _ns(a, model_dir, device, tmp, **kw):
    """The argument namespace the library's cmd_* functions expect."""
    from types import SimpleNamespace

    return SimpleNamespace(
        model=model_dir,
        max_len=a.max_len,
        device=device,
        threads=a.threads,
        limit=a.limit,
        write_smoke=True,
        out=tmp,
        **kw,
    )


def score_idrep(model_dir, a, device):
    """Task 1. Returns {N0_accuracy, N0_n, accuracy: {N: rate}, retention: {N: {k, n, rate}}}."""
    import torch

    DM = env.lib_module("decmech")
    tok, model, layout = load_model(model_dir, device)
    DM.load_lm = lambda path, dev: (tok, model)
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    tmp = "%s.idcurve.%d.json" % (a.out, os.getpid())
    try:
        env.quiet_command(DM.cmd_idcurve)(
            _ns(a, model_dir, device, tmp, n=a.n, batch=a.batch)
        )
        doc = json.load(open(tmp))["idcurves"][
            os.path.basename(os.path.normpath(model_dir))
        ]
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    cell = doc["A_reproduction"]
    return {
        "idreproduction": {
            "N0_accuracy": cell["N0_accuracy"]["rate"],
            "N0_n": cell["N0_accuracy"]["n"],
            "N0_correct": cell["N0_accuracy"]["k"],
            "accuracy": {str(N): cell["N%d_accuracy" % N]["rate"] for N in NS},
            "retention": {str(N): cell["N%d_retention" % N] for N in NS},
            "baseline_most_recent_variable": doc["baseline_A_most_recent_variable"][
                "rate"
            ],
            "n_functions": (doc.get("meta") or {}).get("n_functions"),
            "meta": doc.get("meta"),
        }
    }


def score_bench(model_dir, a, device):
    """Tasks 2 and 3, in the same shape as score_idrep."""
    DM = env.lib_module("decmech")
    tok, model, layout = load_model(model_dir, device)
    DM.load_lm = lambda path, dev: (tok, model)
    name = os.path.basename(os.path.normpath(model_dir))
    tmp = "%s.bench.%d.json" % (a.out, os.getpid())
    out = {}
    try:
        env.quiet_command(DM.cmd_vmloc)(
            _ns(
                a, model_dir, device, tmp, n=a.n, n_items=a.n_items, batch=a.vmloc_batch
            )
        )
        vm = json.load(open(tmp))["varmisuse_locrepair"][name]
        os.remove(tmp)
        env.quiet_command(DM.cmd_cloze)(
            _ns(
                a,
                model_dir,
                device,
                tmp,
                variant="all",
                n_sample=a.n_sample,
                batch=a.cloze_batch,
                per_item=False,
            )
        )
        cz = json.load(open(tmp))["cloze_all"][name]
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    blk = vm["mean"]  # length-normalised log-likelihood, the paper's scoring
    a0 = blk["N0_localization"]
    out["vmloc_localization"] = {
        "N0_accuracy": a0["rate"],
        "N0_n": a0["n"],
        "N0_correct": a0["k"],
        "accuracy": {str(N): blk["N%d" % N]["localization_accuracy"] for N in NS},
        "retention": {str(N): blk["N%d" % N]["retention_localization"] for N in NS},
        "raw": vm,
    }
    c0 = cz["N0_accuracy_safe"]
    out["cloze_all"] = {
        "N0_accuracy": c0["rate"],
        "N0_n": c0["n"],
        "N0_correct": c0["k"],
        "accuracy": {str(N): cz["N%d" % N].get("accuracy_safe") for N in NS},
        "retention": {str(N): cz["N%d" % N]["retention_safe"] for N in NS},
        "raw": cz,
    }
    return out


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--model", required=True, help="Hugging Face directory or training run"
    )
    ap.add_argument("--group", required=True, choices=("idrep", "bench"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument(
        "--n", type=int, default=2000, help="evaluation functions (Appendix D.6)"
    )
    ap.add_argument(
        "--n-items", type=int, default=1600, help="variable-misuse item cap"
    )
    ap.add_argument(
        "--n-sample", type=int, default=3000, help="ClozeTest items sampled"
    )
    ap.add_argument("--max-len", type=int, default=320, help="tokens read per function")
    ap.add_argument(
        "--batch", type=int, default=16, help="batch for identifier reproduction"
    )
    ap.add_argument("--vmloc-batch", type=int, default=128)
    ap.add_argument("--cloze-batch", type=int, default=16)
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="first N functions only (quick checks; not the paper setting)",
    )
    ap.add_argument("--threads", type=int, default=8)
    env.add_name_options(ap)
    return ap


def main(argv=None):
    env.setup()
    a = build_parser().parse_args(argv)
    run = configure(a.run, a.corpus)
    env.guard_names(a)
    a.model = resolve_checkpoint(a.model)
    if a.group == "bench":
        candidates = [
            Path(a.corpus) / ("cloze_all_items_n%d.json" % a.n_sample),
            Path(a.corpus) / "cloze_all_items.json",
        ]
        found = [
            x
            for x in candidates
            if x.exists() and json.loads(x.read_text()).get("n_sample") == a.n_sample
        ]
        if not found:
            raise FileNotFoundError(
                f"{candidates[0]} is missing; run prepare_corpus.py with --cloze {a.n_sample}"
            )
        # The renamed ClozeTest views are written when the corpus is prepared.
        names = json.loads(found[0].read_text()).get("meta", {}).get("names", {})
        wanted = env.names_report().get("seen_sha256")
        if names.get("seen_sha256") != wanted:
            raise ValueError(
                f"{found[0]} was not prepared with this lexicon; "
                "run prepare_corpus.py again with the same --lexicon"
            )
    a.out = str(run / "results" / ("tasks_" + a.group + ".json"))
    config = dict(
        vars(a),
        corpus_sha256=digest(Path(a.corpus) / "real6_corpus.json"),
        checkpoint_sha256=checkpoint_hashes(a.model),
    )
    env.write_json(run / "config.json", config)
    import torch

    use_cuda = a.device == "cuda" or (a.device == "auto" and torch.cuda.is_available())
    dev = "cuda" if use_cuda else "cpu"
    t0 = time.time()
    with (
        open(run / "logs/run.log", "w") as log,
        contextlib.redirect_stdout(Tee(sys.stdout, log)),
    ):
        if a.group == "idrep":
            res = score_idrep(a.model, a, dev)
        else:
            res = score_bench(a.model, a, dev)
    res.update(
        experiment="tasks_" + a.group,
        model=os.path.abspath(a.model),
        n=a.n,
        max_len=a.max_len,
        limit=a.limit,
        seconds=time.time() - t0,
        names=env.names_report(),
    )
    res, nonfinite = env.json_safe_raw(res)
    if nonfinite:
        res["undefined_fields"] = nonfinite
    env.write_json(a.out, res)
    for t in TASKS:
        if t in res:
            r = res[t]
            curve = " ".join(
                "N%s %.3f" % (N, (r["retention"][N] or {}).get("rate") or 0)
                for N in r["retention"]
            )
            print(
                "%-30s N0 %.4f | retention %s"
                % (TITLES[t], r["N0_accuracy"] or 0, curve)
            )
    print("wrote %s (%.1f min)" % (a.out, (time.time() - t0) / 60))
    return 0


if __name__ == "__main__":
    sys.exit(main())

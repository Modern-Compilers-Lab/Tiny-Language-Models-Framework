"""Run the mechanistic protocols (copy score, mean ablation, forced attention, first error)."""

import argparse
import contextlib
import hashlib
import importlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import env  # noqa: E402
from adapter import load_model, resolve_checkpoint  # noqa: E402
from env import write_json  # noqa: E402

MECHANISTIC = ("copyscore", "meanablate", "force", "firsterror")
FURTHER = ("qkov", "upstream", "idswap", "qkfail")
# Follow-up analyses; GPT-BigCode only, so toy.py does not run them on every architecture.
FOLLOWUP = ("predcopy", "rolematch", "stabletok", "features")
# Runs on every architecture: the copy heads as a pointer over the variables.
POINTER = ("pointer", "pointerprobe", "conflict", "continuation", "alias", "routes")
ENTRIES = (
    "fig7a",
    "zero",
    "mean",
    "force",
    "firsterror",
    "idrep",
    "bench",
    "comp",
    "vm",
)


def default_run():
    from other_models.runtime import output_path

    return output_path("experiments") / time.strftime("%Y%m%d-%H%M%S")


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for f in self.streams:
            f.write(s)
            f.flush()

    def flush(self):
        for f in self.streams:
            f.flush()


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def checkpoint_hashes(model):
    return {
        p.name: digest(p)
        for p in sorted(Path(model).glob("*"))
        if p.is_file() and p.suffix in (".json", ".safetensors", ".bin")
    }


def configure(run, corpus):
    """Create the run folders and point every cache inside the run."""
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    for sub in ("logs", "results", "cache"):
        (run / sub).mkdir(exist_ok=True)
    for key in ("HF_HOME", "XDG_CACHE_HOME", "MPLCONFIGDIR", "TORCH_HOME"):
        os.environ[key] = str(run / "cache")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["RENAMING_WORK"] = str(run)
    os.environ["WHYSCALE_CACHE"] = str(Path(corpus).resolve())
    env.lib_module("whyscale").CACHE = str(Path(corpus).resolve())
    return run


def parser(experiment=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--suite",
        choices=["mechanistic", "paper"],
        default="mechanistic",
        help="paper runs every exp_*.py entry point, each in its own process",
    )
    p.add_argument("--config", help="JSON defaults; explicit options override them")
    p.add_argument("--model", help="Hugging Face directory or training run with model/")
    p.add_argument(
        "--run",
        help="output directory (default: experiments in paths.json/<timestamp>)",
    )
    p.add_argument("--corpus", help="folder containing real6_corpus.json")
    p.add_argument("--experiments", default=experiment or ",".join(MECHANISTIC))
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    p.add_argument("--n", type=int, default=2000, help="evaluation functions")
    p.add_argument("--limit", type=int, default=0, help="first N functions only")
    p.add_argument("--max-len", type=int, default=320)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--kmax", type=int, default=15, help="ablation sweep k = 1..kmax")
    p.add_argument("--n-random", type=int, default=10)
    p.add_argument("--n-random-k3", type=int, default=50)
    p.add_argument("--ks", default="3,12", help="forced-attention head counts")
    p.add_argument(
        "--entries", help="suite only: comma-separated subset of " + ",".join(ENTRIES)
    )
    p.add_argument(
        "--n-items", type=int, default=1600, help="suite only: variable-misuse item cap"
    )
    p.add_argument(
        "--n-sample", type=int, default=3000, help="suite only: ClozeTest cache size"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rename-seed", type=int, default=564)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--layers", help="comma-separated zero-based layers to rank")
    p.add_argument("--heads", help="comma-separated L:H pairs to rank")
    env.add_name_options(p)
    p.add_argument(
        "--ov-rank", type=int, default=10, help="A3: rank that counts as writing a name"
    )
    p.add_argument(
        "--qk-mass", type=float, default=0.5, help="A3: attention of a focused head"
    )
    p.add_argument(
        "--weight-tokens",
        type=int,
        default=2000,
        help="A3: tokens in the weight scores",
    )
    p.add_argument(
        "--weight-queries", type=int, default=20, help="A3: query tokens, weight scores"
    )
    p.add_argument("--receivers", type=int, default=3, help="A4: copy heads to patch")
    p.add_argument(
        "--senders",
        choices=["all", "top-level"],
        default="all",
        help="A4: every head and MLP, or only the whole stream and the embeddings",
    )
    p.add_argument(
        "--item-filter",
        choices=["failures", "wrong"],
        default="failures",
        help="A4: pairs with a familiar success, or every wrong unfamiliar item",
    )
    p.add_argument(
        "--max-items", type=int, default=400, help="A4: pairs to patch; 0 keeps all"
    )
    p.add_argument(
        "--id-pool", type=int, default=3000, help="frequent names usable as ID names"
    )
    p.add_argument(
        "--bank-per-length",
        type=int,
        default=1000,
        help="A4: unseen names drawn per name length",
    )
    p.add_argument("--qk-heads", type=int, default=3, help="QK: copy heads to analyse")
    p.add_argument(
        "--qk-items",
        type=int,
        default=400,
        help="QK5: failures and retained items to edit, each; 0 keeps all",
    )
    p.add_argument("--qk-top", type=int, default=12, help="QK1: parts listed per side")
    p.add_argument(
        "--steer-alphas",
        default="0.5,1,2",
        help="QK5: multiples of the frequency direction added to the keys",
    )
    p.add_argument("--roles", help="rolematch: folder with roles.json from roles.py")
    p.add_argument(
        "--pointer-controls",
        type=int,
        default=4,
        help="pointer: control positions per function, where no variable follows",
    )
    p.add_argument(
        "--probe-layers", help="pointerprobe: comma-separated layers (default: five, spread)"
    )
    p.add_argument("--probe-rank", type=int, default=64, help="pointerprobe: head dimension")
    p.add_argument("--probe-epochs", type=int, default=30)
    p.add_argument("--probe-batch", type=int, default=256)
    p.add_argument("--probe-lr", type=float, default=2e-3)
    p.add_argument("--probe-decay", type=float, default=1e-2)
    p.add_argument(
        "--alias-pool", type=int, default=100, help="alias: size of the pool of generic names"
    )
    p.add_argument(
        "--alias-views",
        help="alias: comma-separated ways of choosing aliases (generic, letters, role, slots); "
        "default: all that the model and the options allow",
    )
    p.add_argument(
        "--route-pairs",
        type=int,
        default=3,
        help="routes: views in which the names of two locals are exchanged",
    )
    p.add_argument(
        "--bos",
        action="store_true",
        help="pointer, conflict, continuation: start every text with the tokenizer's BOS token, for "
        "published models that were trained that way",
    )
    p.add_argument("--arm", default="unspecified", help="training condition label")
    p.add_argument("--training-seed", type=int)
    p.add_argument(
        "--resume",
        action="store_true",
        help="skip completed modules after checking config and hashes",
    )
    return p


def main(argv=None, experiment=None):
    p = parser(experiment)
    pre, _ = p.parse_known_args(argv)
    if pre.config:
        p.set_defaults(**json.loads(Path(pre.config).read_text()))
    a = p.parse_args(argv)
    if experiment:
        a.experiments = experiment
    if not a.model or not a.corpus:
        p.error("--model and --corpus are required")
    if a.allow_seen_names and a.lexicon:
        p.error("--lexicon and --allow-seen-names exclude each other")
    if not (a.allow_seen_names or a.lexicon):
        p.error("--lexicon is required (see lexicon.py), or --allow-seen-names")
    if a.suite == "paper":
        return paper_suite(a)
    if os.environ.get("PYTHONHASHSEED") != "0":
        p.error("Start Python with PYTHONHASHSEED=0")
    run = configure(a.run or default_run(), a.corpus)
    env.guard_names(a)
    import torch
    import transformers

    torch.set_num_threads(a.threads)
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no GPU is visible")
    a.model = resolve_checkpoint(a.model)
    a.ks = [int(k) for k in a.ks.split(",")] if isinstance(a.ks, str) else a.ks
    if isinstance(a.steer_alphas, str):
        a.steer_alphas = [float(x) for x in a.steer_alphas.split(",")]
    if isinstance(a.layers, str):
        a.layers = [int(x) for x in a.layers.split(",")]
    if isinstance(a.heads, str):
        a.heads = [tuple(map(int, x.split(":"))) for x in a.heads.split(",")]
    if (
        min(a.n, a.batch, a.threads, a.max_len, a.n_random, a.n_random_k3) < 1
        or a.kmax < 0
    ):
        raise ValueError("Sample, batch and sweep options must be positive")
    experiments = a.experiments.split(",")
    known = MECHANISTIC + FURTHER + FOLLOWUP + POINTER
    if not set(experiments) <= set(known):
        raise ValueError(f"Unknown experiment; choose from {', '.join(known)}")
    if set(experiments) & set(FURTHER + FOLLOWUP) and not a.lexicon:
        raise ValueError(f"{', '.join(FURTHER + FOLLOWUP)} need --lexicon")
    if "rolematch" in experiments and not a.roles:
        raise ValueError("rolematch needs --roles (see roles.py)")
    if {"qkov", "qkfail", "stabletok"} & set(experiments) and not (
        Path(a.lexicon) / "token_counts.npy"
    ).exists():
        raise FileNotFoundError(
            f"{Path(a.lexicon) / 'token_counts.npy'} is missing; run lexicon.py with "
            "--tokenizer and list this model's training JSONL first"
        )
    config = vars(a).copy()
    config.pop("resume")
    config.pop("run")
    config["corpus_sha256"] = digest(Path(a.corpus) / "real6_corpus.json")
    config["source_sha256"] = {
        p.name: digest(p) for p in sorted(HERE.glob("*.py")) if p.name != "report.py"
    }
    config["checkpoint_sha256"] = checkpoint_hashes(a.model)
    config["names"] = env.names_report()
    if (run / "config.json").exists():
        if not a.resume:
            raise ValueError(
                "Run directory already has a config; use a new run or --resume"
            )
        if json.loads((run / "config.json").read_text()) != config:
            raise ValueError("Resume config, source, data or checkpoint mismatch")
    write_json(run / "config.json", config)
    write_json(
        run / "environment.json",
        dict(
            python=sys.version,
            torch=torch.__version__,
            transformers=transformers.__version__,
            device=a.device,
            host=platform.node(),
        ),
    )
    with (
        open(run / "logs/run.log", "a") as log,
        contextlib.redirect_stdout(Tee(sys.stdout, log)),
    ):
        tok, model, layout = load_model(a.model, a.device)

        # The scoring functions read the model through this object and use the path
        # only as a label.
        class Source:
            tokenizer = tok
            causal_lm = model
            device = a.device

            def __fspath__(self):
                return a.model

        source = Source()
        tracked = list(layout.projections) + [
            layout.value_module(m) for m in layout.attentions
        ]
        for name in experiments:
            dest = run / "results" / (name + ".json")
            if a.resume and dest.exists():
                continue
            args = argparse.Namespace(**vars(a))
            if name in ("force", "firsterror") + FURTHER + FOLLOWUP + POINTER:
                delattr(args, "kmax")
            if name in ("force", "qkov", "idswap", "stabletok", "pointer", "routes"):
                layout.validate_k(a.ks)
            if name == "upstream":
                layout.validate_k([a.receivers])
            if name in ("qkfail", "features", "predcopy", "rolematch", "conflict", "continuation", "alias",
                        "routes"):
                layout.validate_k([a.qk_heads])
            if name in ("copyscore", "meanablate") and a.kmax:
                layout.validate_k([a.kmax])
            start = time.time()
            print("START", name, flush=True)
            # Remove any hook a module leaves behind, also when it raises.
            old = [
                (dict(m._forward_hooks), dict(m._forward_pre_hooks)) for m in tracked
            ]
            try:
                result = importlib.import_module(name).score_snapshot(
                    source, args, a.device
                )
            finally:
                for m, (post, pre_hooks) in zip(tracked, old):
                    for k in set(m._forward_hooks) - set(post):
                        del m._forward_hooks[k]
                    for k in set(m._forward_pre_hooks) - set(pre_hooks):
                        del m._forward_pre_hooks[k]
            result.update(
                experiment=name, seconds=time.time() - start, architecture=layout.arch
            )
            result["names"] = dict(env.names_report(), **result.get("names", {}))
            if name in FURTHER + FOLLOWUP + POINTER:
                result, nonfinite = env.json_safe_raw(result)
                if nonfinite:
                    result["undefined_fields"] = nonfinite
            write_json(dest, result)
            print("DONE", name, round(result["seconds"], 1), flush=True)
    from score import summarize

    write_json(run / "results/metrics.json", summarize(run))
    return 0


def paper_suite(a):
    """Run every entry point in its own process; the library has process-wide settings."""
    root = Path(a.run or default_run()).resolve()
    common = ["--model", a.model, "--corpus", a.corpus, "--device", a.device]
    common += ["--n", str(a.n), "--limit", str(a.limit), "--max-len", str(a.max_len)]
    common += ["--batch", str(a.batch), "--threads", str(a.threads)]
    ks = a.ks if isinstance(a.ks, str) else ",".join(map(str, a.ks))
    entries = [
        ("fig7a", "exp_fig7a_copy_score.py", []),
        ("zero", "exp_zero_ablation.py", []),
        ("mean", "exp_fig7b_mean_ablation.py", []),
        ("force", "exp_table6_forced_attention.py", []),
        ("firsterror", "exp_e2_paired_first_error.py", []),
        ("idrep", "exp_fig6_fig16_tasks.py", ["--group", "idrep"]),
        (
            "bench",
            "exp_fig6_fig16_tasks.py",
            ["--group", "bench", "--n-items", str(a.n_items)]
            + ["--n-sample", str(a.n_sample)],
        ),
        ("comp", "exp_d5_nonidentifier.py", []),
        ("vm", "exp_d5_misuse_detection.py", []),
    ]
    mechanistic = ("fig7a", "zero", "mean", "force", "firsterror")
    chosen = a.entries.split(",") if a.entries else ENTRIES
    if not set(chosen) <= set(ENTRIES):
        raise ValueError(f"Unknown entry; choose from {', '.join(ENTRIES)}")
    for label, script, extra in entries:
        if label not in chosen:
            continue
        options = common + ["--run", str(root / label)] + extra
        options += ["--lexicon", a.lexicon] if a.lexicon else ["--allow-seen-names"]
        if label in mechanistic:
            options += [
                "--kmax",
                str(a.kmax),
                "--ks",
                ks,
                "--n-random",
                str(a.n_random),
            ]
            options += ["--n-random-k3", str(a.n_random_k3), "--seed", str(a.seed)]
            options += ["--rename-seed", str(a.rename_seed)]
            options += ["--split-seed", str(a.split_seed), "--arm", a.arm]
            if a.training_seed is not None:
                options += ["--training-seed", str(a.training_seed)]
            if a.layers:
                options += ["--layers", a.layers]
            if a.heads:
                options += ["--heads", a.heads]
            if a.resume:
                options += ["--resume"]
        environment = dict(os.environ, PYTHONHASHSEED="0")
        subprocess.run(
            [sys.executable, str(HERE / script), *options], check=True, env=environment
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

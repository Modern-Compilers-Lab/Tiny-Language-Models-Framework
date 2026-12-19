"""Can reference tokens (VREF) replace names, and does a LoRA adapter teach a 19M model to use them?

Zakaria's reference-token line (hpc/10_multilang_data, 9_adapt, 11_crosslang, 12_gate), run
unchanged: build the multilingual training files (handles / random / mixed / matched3 ...),
adapt a 19M model with low-rank adapters on each, then read every model, adapted or not, with
crosslang (Python, JavaScript, Java, Go; original, unseen, prefixed, swapped, reference-token
namings; --renamings 7 for the votes) and gate (how much the model expects the names).
See README.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runner  # noqa: E402
from tinylm import cli, profile, results  # noqa: E402

B = runner.BASELINE
# Adapter training files: multilang arms (10_multilang_data) and CodeParrot arms (9_adapt).
ADAPT = {"none": None, "handles": "handles", "random": "random", "mixed": "mixed",
         "matched3": "matched3", "mplain": "plain", "halfvar": "codeparrot-halfvar", "plain": "codeparrot"}
# Not adapted but trained from scratch on reference tokens (8_slots_data + 5_train_variant ARM=slots|slotsall):
# half of the variables of each function (slots), or all of them (slotsall). They have no source model, so
# their cells exist for the baseline only.
TRAINED = {"trained-slots": f"{B}-slots-s2", "trained-slotsall": f"{B}-slotsall-s2"}
SLOTS = {"handles", "mixed", "matched3"}                    # adapt.py --slots (adds the tokens)
SOURCES = [B, f"{B}-halfvar-s2"]
EXPERIMENTS = ["crosslang", "gate"]


def run(source, adapter, experiment):
    if experiment == "gate" and adapter != "none":
        print("gate reads the models as they are (their 12_gate on unadapted models); skipped")
        return
    if adapter in TRAINED and source != B:
        print(f"{adapter} is a model of its own, read once, with --source {B}; skipped")
        return
    if adapter in TRAINED:
        model = runner.model_source(TRAINED[adapter])
    else:
        model = runner.model_source(source) if adapter == "none" else _adapted(source, adapter)
    small = profile.smoke()
    out = results.folder() / experiment
    script = "crosslang.py" if experiment == "crosslang" else "gate.py"
    args = ["--model", model, "--data-dir", runner.work() / "datasets/multilang/test", "--out", out,
            "--device", runner.device(), *(["--dtype", "float32", "--limit", "6"] if small else [])]
    if experiment == "crosslang":
        args += ["--renamings", "1" if small else "7", *(["--lines", "2"] if small else [])]
    runner.script(script, *args, name=experiment)
    runner.save_flat(f"{experiment}.csv", out / f"{experiment}.json", model=source, adapter=adapter,
                      arm=runner.arm_of(source), training_seed=runner.MODELS[source]["seed"], experiment=experiment)


def _adapted(source, adapter):
    """Their 9_adapt for one arm; the training file is built first if missing (10_multilang_data)."""
    data = runner.work() / "datasets"
    arm = ADAPT[adapter]
    if arm.startswith("codeparrot"):
        file = data / arm / "data/codeparrot.jsonl"
    else:
        file = data / "multilang" / f"{arm}.jsonl"
        if not Path(f"{file}.manifest.json").exists():
            runner.script("multidata.py", "build", "--input", data / "multilang/train",
                           "--languages", "python,javascript,java", "--arm", arm,
                           "--per-language", "20" if profile.smoke() else "60000", "--out", file, name="multidata")
    label = f"{source}-adapt-{adapter}"
    out = (runner.work() / "models_smoke" if profile.smoke() else runner.work() / "models") / label
    if not (out / "results/training.json").exists():
        small = ["--steps", "2", "--docs", "20", "--max-len", "64", "--batch", "2", "--micro-batch", "1",
                 "--eval-blocks", "2", "--warmup", "1", "--dtype", "float32"] if profile.smoke() else []
        runner.script("adapt.py", "--model", runner.model_source(source), "--data", file, "--out", out,
                       "--device", runner.device(), *(["--slots"] if adapter in SLOTS else []), *small, name="adapt")
    return out / "model"


def summarize():
    runner.summarize_modules(EXPERIMENTS, headline=r"accuracy|whole|among|line|ens_",
                               index=("experiment", "model", "adapter", "arm", "training_seed"))


if __name__ == "__main__":
    cli(run, grid=dict(source=SOURCES, adapter=[*ADAPT, *TRAINED], experiment=EXPERIMENTS),
        summarize=summarize, renamed={"analysis": "experiment"},
        resources=dict(gpus=1, hours=3, cpus=4, memory="32G"))

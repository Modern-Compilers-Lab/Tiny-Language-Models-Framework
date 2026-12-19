"""Why do the copy heads fail on renamed names: they do not find the name, or do not write it?

Zakaria's "further" and "follow-up" protocols (their run.py groups FURTHER and FOLLOWUP; hpc/
4_experiments.sbatch tasks "further" and "qk"): id-to-id (is a seen name as damaging as an
unseen one), A3 qk-ov, A4 upstream path patching, QK1-QK5 qk-failure, and the follow-ups
predcopy, rolematch, stabletok, features. Run unchanged on the 19M models. See README.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runner  # noqa: E402
from tinylm import cli, profile, results  # noqa: E402

B = runner.BASELINE
MODELS = [B, f"{B}-s3", f"{B}-halfvar-s2", f"{B}-halfvar-s3", "llama-codeparrot-lr3e-4-s2"]
EXPERIMENTS = ["idswap", "qkov", "upstream", "qkfail", "predcopy", "rolematch", "stabletok", "features"]
GPT_BIGCODE_ONLY = {"predcopy", "rolematch", "stabletok", "features"}   # their FOLLOWUP group


def run(model, experiment):
    if experiment in GPT_BIGCODE_ONLY and runner.MODELS[model]["arch"] != "gpt_bigcode":
        print(f"{experiment} runs on GPT-BigCode models only (their run.py FOLLOWUP); skipped for {model}")
        return
    extra = []
    if experiment == "rolematch":          # names per role, from the first lexicon file (their roles.py)
        roles = results.folder() / "roles"
        runner.script("roles.py",
                       "--input", runner.work() / "datasets/codeparrot/data/codeparrot.jsonl",
                       "--output", roles, *(["--docs", "200"] if profile.smoke() else []),
                       name="roles")
        extra = ["--roles", roles]
    runner.run_module(model, experiment, extra=extra)


def summarize():
    runner.summarize_modules(EXPERIMENTS,
                               headline=r"retention|gap|accuracy|rate|share|rescue|delta")


if __name__ == "__main__":
    cli(run, grid=dict(model=MODELS, experiment=EXPERIMENTS), summarize=summarize, renamed={"analysis": "experiment"},
        resources=dict(gpus=1, hours=4, cpus=4, memory="32G"))

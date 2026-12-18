"""Why do the copy heads fail on renamed names: they do not find the name, or do not write it?

Zakaria's "further" and "follow-up" protocols (his run.py groups FURTHER and FOLLOWUP; hpc/
4_experiments.sbatch tasks "further" and "qk"): id-to-id (is a seen name as damaging as an
unseen one), A3 qk-ov, A4 upstream path patching, QK1-QK5 qk-failure, and the follow-ups
predcopy, rolematch, stabletok, features. Run unchanged on the 19M models. See README.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import zakaria  # noqa: E402
from codelab import cli, profile, results  # noqa: E402

B = zakaria.BASELINE
MODELS = [B, f"{B}-s3", f"{B}-halfvar-s2", f"{B}-halfvar-s3", "llama-codeparrot-lr3e-4-s2"]
ANALYSES = ["idswap", "qkov", "upstream", "qkfail", "predcopy", "rolematch", "stabletok", "features"]
GPT_BIGCODE_ONLY = {"predcopy", "rolematch", "stabletok", "features"}   # his FOLLOWUP group


def run(model, analysis):
    if analysis in GPT_BIGCODE_ONLY and zakaria.MODELS[model]["arch"] != "gpt_bigcode":
        print(f"{analysis} runs on GPT-BigCode models only (his run.py FOLLOWUP); skipped for {model}")
        return
    extra = []
    if analysis == "rolematch":            # names per role, from the first lexicon file (his roles.py)
        roles = results.folder() / "roles"
        zakaria.script("roles.py",
                       "--input", zakaria.work() / "datasets/codeparrot/data/codeparrot.jsonl",
                       "--output", roles, *(["--docs", "200"] if profile.smoke() else []),
                       name="roles")
        extra = ["--roles", roles]
    zakaria.analysis_cell(model, analysis, extra=extra)


def summarize():
    zakaria.summarize_analyses(ANALYSES,
                               headline=r"retention|gap|accuracy|rate|share|rescue|delta")


if __name__ == "__main__":
    cli(run, grid=dict(model=MODELS, analysis=ANALYSES), summarize=summarize,
        resources=dict(gpus=1, hours=4, cpus=4, memory="32G"))

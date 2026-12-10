"""Entry points of the variable-renaming experiment.

Each action runs one script of experiments/robustness_to_variable_renaming/ in a
new Python process started with PYTHONHASHSEED=0. The scoring library seeds its
renamed views with string hashes and changes process-wide settings, so the
experiments never share a process. Arguments after the action are passed to the
script unchanged; `experiment ACTION --help` lists them.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parent / "robustness_to_variable_renaming"

ACTIONS = {
    "prepare": ("prepare_corpus.py", "Build the evaluation corpus and ClozeTest cache"),
    "transform": ("transform.py", "Create a plain, halfvar, highdiv or slots training set"),
    "tasks": (
        "exp_fig6_fig16_tasks.py",
        "Figure 6 / Table 4 tasks (--group idrep|bench)",
    ),
    "copy-score": ("exp_fig7a_copy_score.py", "Figure 7A copy score"),
    "zero-ablation": ("exp_zero_ablation.py", "Section 4.5 zero ablation"),
    "mean-ablation": ("exp_fig7b_mean_ablation.py", "Figure 7B mean ablation"),
    "forced-attention": ("exp_table6_forced_attention.py", "Table 6 forced attention"),
    "first-error": ("exp_e2_paired_first_error.py", "Appendix E.2 paired first error"),
    "nonidentifier": (
        "exp_d5_nonidentifier.py",
        "Appendix D.5 non-identifier accuracy",
    ),
    "misuse-detection": ("exp_d5_misuse_detection.py", "Appendix D.5 misuse detection"),
    "lexicon": ("lexicon.py", "Record the names and tokens of the training data"),
    "qk-ov": ("exp_a3_qk_ov.py", "A3: find or write failure inside the copy heads"),
    "upstream": ("exp_a4_upstream.py", "A4: path patching into the copy heads"),
    "qk-failure": (
        "exp_qk_failure.py",
        "QK1-QK5: why the copy heads look in the wrong place",
    ),
    "id-to-id": ("exp_id_to_id.py", "Renaming to training names against OOD names"),
    "pointer": (
        "exp_pointer.py",
        "Copy heads as a pointer over variables: hedging, edits without the answer",
    ),
    "conflict": (
        "exp_conflict.py",
        "Original, familiar, unseen and exchanged names: does the name or the structure win",
    ),
    "alias": (
        "exp_alias.py",
        "A wrapper that replaces local variables by aliases chosen from structure alone",
    ),
    "continuation": (
        "exp_continuation.py",
        "The heads at the second token of a name, where it can be matched, against the first",
    ),
    "functions": (
        "multidata.py",
        "Functions of several languages: export them, or build a training file (plain, handles, random)",
    ),
    "adapt": (
        "adapt.py",
        "Adapt a model of any architecture with low-rank adapters and the reference tokens",
    ),
    "crosslang": (
        "crosslang.py",
        "Uses of variables in several languages, with unseen names and through reference tokens",
    ),
    "pointer-probe": (
        "exp_pointer_probe.py",
        "A trained head on the frozen stream: could a head point at the right variable",
    ),
    "mechanistic": ("run.py", "The four mechanistic protocols in one process"),
    "report": ("report.py", "Mean and sample SD over seeds, by training condition"),
    "toy": ("toy.py", "Check every protocol on small random models"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=["list", "suite", *ACTIONS])
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.action == "list":
        result = dict(
            experiment=EXPERIMENT.name,
            actions={
                k: dict(script=v[0], description=v[1]) for k, v in ACTIONS.items()
            },
            suite="every paper entry point, each in its own process (run.py --suite paper)",
        )
        print(json.dumps(result, indent=2))
        return result
    if args.action == "suite":
        script, extra = "run.py", ["--suite", "paper"]
    else:
        script, extra = ACTIONS[args.action][0], []
    environment = dict(os.environ, PYTHONHASHSEED="0")
    command = [sys.executable, str(EXPERIMENT / script), *extra, *args.arguments]
    code = subprocess.run(command, env=environment).returncode
    if code:
        sys.exit(code)
    return 0

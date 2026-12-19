"""How does a TinyTracer trained on Tiny-alpha (or beta) do on five out-of-distribution test sets?
(TinyLM Sec. q2a "Evaluation of the Base Model"; ICLR App. C.2 base numbers)

The base model (ALiBi, character-level) is scored on its in-distribution test set and on longer
snippets (LS), deeper nesting (DN), denser control flow (DCF), mixed operators (MO) and unseen
variable names (UV). See README.md.
"""
import sys
from pathlib import Path

import pandas as pd

from tinylm import cli, profile, results
from tinylm.data import tinypy

sys.path.insert(0, str(Path(__file__).parents[1]))
import tinylm_tracers as tl  # noqa: E402

LANGUAGES = ["alpha", "beta"]
SOURCES = ["logs", "stored", "retrain"]
# logs:    hard/soft accuracy printed by Ibrahim's eval.py (asset ibrahim_logs)
# stored:  their experiment_reboot/exp1_{language} best-model.pth re-scored on their test files
# retrain: their RQ1 generators and recipe, retrained by TinyLM (cluster)
N_PROGRAMS = 20_000_000                  # the "20m" training set (alpha_0.X/20m)
SNAPSHOTS = 10                           # exp1: eval_interval = max_iters / 10
CHECKPOINT = "experiment_reboot/exp1_{language}/checkpoints1/best-model.pth"  # under ibrahim_checkpoints (checked on the original machine)
# test files under ibrahim_datasets: tl.stored_test_file(language, set, "20m") (checked on the original machine)
LOGS = "experiment_reboot"                                              # under ibrahim_logs
VOCAB = {"alpha": 52, "beta": 57}


def run(language, source):
    if source == "logs":
        return read_logs(language)
    if source == "stored":
        if profile.smoke():
            raise profile.MissingAsset("smoke: the stored path needs Ibrahim's checkpoints and test files")
        model = tl.load_checkpoint(profile.path("ibrahim_checkpoints") / CHECKPOINT.format(language=language))
        sets = {k: tinypy.read_trace_file(profile.path("ibrahim_datasets") / tl.stored_test_file(language, k, "20m"))
                for k in tl.TEST_SETS}
    else:
        folder = tl.trained(str(tl.rq1_script(language)), N_PROGRAMS, seed=1, spec=language,
                            snapshots=SNAPSHOTS, vocab_size=VOCAB[language], smoke=profile.smoke())
        model = tl.load_snapshot(tl.snapshots(folder)[-1])
        n = 8 if profile.smoke() else 2 * tl.TEST_SIZE
        sets = {"ID": tinypy.read_trace_file(folder / "test.txt"),
                **tl.ood_test_sets(language, n)}
    results.save("scores.csv", pd.DataFrame(tl.score_sets(model, sets, language, source=source)))


def read_logs(language):
    root = profile.path("ibrahim_logs") / LOGS
    if not root.exists():
        raise profile.MissingAsset(f"ibrahim_logs not available here ({root}); run on the original machine")
    # exp1_{language} only (the base model; exp3/exp4 are nesting_depth and the PE ablation);
    # test = paper key (tl.LOG_TESTS), a hard of 0 stays 0 (was None before 17 Dec)
    rows = [tl.log_row(log, language=language, source="logs")
            for log in sorted((root / f"exp1_{language}").rglob("model-eval.log"))]
    results.save("scores.csv", pd.DataFrame(rows))


def summarize():
    d = results.read("scores.csv", which="smoke" if profile.smoke() else "latest")
    table = d.pivot_table(index=["language", "source"], columns="test", values="hard", aggfunc="first")
    results.save("base_model_ood.csv", (100 * table).round(2).reset_index())
    print((100 * table).round(2).to_string())


if __name__ == "__main__":
    cli(run, grid=dict(language=LANGUAGES, source=SOURCES), summarize=summarize,
        resources=dict(gpus=4, hours=3))

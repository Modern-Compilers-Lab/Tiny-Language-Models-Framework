"""Do the positional encoding or the tokenizer change OOD tracing? (TinyLM tab:combined-ablation,
tab:combined-ablation-extended; ICLR App. C.3 Table 3)

Six TinyTracers per language: ALiBi, APE, RoPE, RPB with the character-level tokenizer (CL), and
ALiBi with byte-level BPE (BBPE) or SentencePiece unigram (SP); each scored on ID and the five OOD
sets. See README.md.
"""
import sys
from pathlib import Path

import pandas as pd

from tinylm import cli, profile, results
from tinylm.data import tinypy

sys.path.insert(0, str(Path(__file__).parents[1]))
import tinylm_tracers as tl  # noqa: E402

VARIANTS = {"alibi_cl": ("alibi", "cl"), "ape_cl": ("ape", "cl"), "rope_cl": ("rope", "cl"),
            "rpb_cl": ("rpb", "cl"), "alibi_bbpe": ("alibi", "bbpe"), "alibi_sp": ("alibi", "sp")}
LANGUAGES = ["alpha", "beta"]
SOURCES = ["logs", "retrain"]
# logs:    Ibrahim's evaluation outputs (asset ibrahim_logs; no checkpoints were found, so there is
#          no "stored" source): source "logs" = experiment_reboot/exp4_{language}/{folder}/results
#          and, for alibi_cl (the base model), exp1_{language}/results: the printed tables come
#          from these (17 Dec: every printed beta row and alpha RPB/BBPE/SP equal them; see README).
#          Also read, under other source names: exp4_beta/ROPE_CL/results1 ("logs_results1") and
#          the_great_ablation/{language}/{folder}/eval_checkpoints{N}_* ("logs_ablation{N}", five
#          runs on older test files, none of which is the printed table).
# retrain: their RQ1 generators, TinyLM models with the variant's position / tokenizer (cluster)
REBOOT_FOLDERS = {"alibi_cl": "exp1_{language}", "ape_cl": "exp4_{language}/APE_CL",
                  "rope_cl": "exp4_{language}/ROPE_CL", "rpb_cl": "exp4_{language}/RPB_CL",
                  "alibi_bbpe": "exp4_{language}/ALIBI_BPE", "alibi_sp": "exp4_{language}/ALIBI_SP"}
LOG_FOLDERS = {"alibi_cl": "alibiCL", "ape_cl": "apeCL", "rope_cl": "ropeCL", "rpb_cl": "rpbCL",
               "alibi_bbpe": "ropeBPE", "alibi_sp": "ropeUNIGRAM"}     # the_great_ablation folder names as found
N_PROGRAMS, SNAPSHOTS = 20_000_000, 10
SEEDS = {"beta": {"rope_cl": 2}}                                       # exp4_beta_RoPE used base_seed 2


def run(variant, language, source):
    position, tok = VARIANTS[variant]
    if source == "logs":
        return read_logs(variant, language)
    if tok == "sp" and not _has_sentencepiece():
        raise profile.MissingAsset("the SP variant needs the sentencepiece package")
    folder = tl.trained(str(tl.rq1_script(language)), N_PROGRAMS, seed=SEEDS.get(language, {}).get(variant, 1),
                        spec=language, snapshots=SNAPSHOTS, vocab_size=57 if language == "beta" else 52,
                        overrides=(("position", position),), smoke=profile.smoke(), tokenizer_name=tok)
    net = tl.load_snapshot(tl.snapshots(folder)[-1])
    n = 8 if profile.smoke() else 2 * tl.TEST_SIZE
    sets = {"ID": tinypy.read_trace_file(folder / "test.txt"),
            **tl.ood_test_sets(language, n)}
    if profile.smoke():      # the window decoding of APE, RoPE and RPB has no cache: two short programs per set are enough
        sets = {name: sorted(data, key=lambda r: len(str(r)))[:2] for name, data in sets.items()}
    rows = tl.score_sets(net, sets, language, tokenizer_name=tok, variant=variant, source=source)
    results.save("scores.csv", pd.DataFrame(rows))


def _has_sentencepiece():
    try:
        import sentencepiece  # noqa: F401
        return True
    except ImportError:
        return False


def read_logs(variant, language):
    reboot = profile.path("ibrahim_logs") / "experiment_reboot" / REBOOT_FOLDERS[variant].format(language=language)
    root = profile.path("ibrahim_logs") / "the_great_ablation" / language / LOG_FOLDERS[variant]
    if not reboot.exists() and not root.exists():
        raise profile.MissingAsset(f"ibrahim_logs not available here ({reboot}); run on the original machine")
    rows = []
    for results_dir in sorted(reboot.glob("results*")):          # results; beta ROPE_CL also results1
        source = "logs" if results_dir.name == "results" else f"logs_{results_dir.name}"
        rows += [tl.log_row(log, variant=variant, language=language, source=source)
                 for log in sorted(results_dir.glob("*/model-eval.log"))]
    for log in sorted(root.glob("eval_checkpoints*/model-eval.log")):
        row = tl.log_row(log, variant=variant, language=language)
        rows.append(dict(row, source=f"logs_ablation{row['eval_run']}"))
    results.save("scores.csv", pd.DataFrame(rows))
    for xlsx in root.parent.glob("*.xlsx"):          # model_accuracies.xlsx: copied as CSV for reading
        pd.read_excel(xlsx).to_csv(results.folder() / f"{xlsx.stem}.csv", index=False)


def summarize():
    d = results.read("scores.csv", which="smoke" if profile.smoke() else "latest")
    columns = ["ID", "LS", "DN", "MO", "DCF", "UV"]
    t = d.pivot_table(index=["language", "source", "variant"], columns="test", values="hard", aggfunc="first")
    t = (100 * t.reindex(columns=[c for c in columns if c in t.columns])).round(2)
    results.save("table_combined_ablation.csv", t.reset_index())
    print(t.to_string())


if __name__ == "__main__":
    cli(run, grid=dict(variant=list(VARIANTS), language=LANGUAGES, source=SOURCES), summarize=summarize,
        resources=dict(gpus=4, hours=3))

"""Retrain the 19.1M StarCoder models (plain, halfvar, highdiv x seeds 1337-1339) with TinyLM.

The R1 check of the small-scale real-code results: same token streams as the October runs
(prepared by the original preparation workers), same recipe (STARCODER_SMALL = the original
Muon/AdamW trainer settings), TinyLM's trainer. The retrained models are scored by
realcode/retention_19m and realcode/copy_heads_19m with CHECKPOINTS = "retrained". See README.md.
"""
import json
import os
import sys
from pathlib import Path

from tinylm import cli, profile, results, runs, train  # noqa: E402
from tinylm.store import stored  # noqa: E402
from tinylm.train import STARCODER_SMALL, TokenStream  # noqa: E402

ARMS = ["plain", "halfvar", "highdiv"]
SEEDS = [1337, 1338, 1339]
# Which prepared stream each arm trains on (strict.py train_starcoder): (treatment, file).
STREAMS = {"plain": ("halfvar", "train_plain.bin"),        # the untouched documents
           "halfvar": ("halfvar", "train_rename.bin"),     # each local renamed with p = 0.5
           "highdiv": ("rename", "train_rename.bin")}      # every local renamed
VAL_MOD = 512                                              # 1 kept document in 512 -> validation
VOCAB = 49152                                              # tiny_starcoder_py
TOKENIZER = "bigcode/tiny_starcoder_py"
# The original stream preparation (prep.py and corpus.py), in this repository.
PREP = Path(__file__).parents[3] / "originals/other_models/experiments/robustness_to_variable_renaming/lib"


def _tokenizer():
    """tiny_starcoder_py's tokenizer: the toy one in smoke, the folder of the stored models if the
    profile has it, else the Hugging Face name (downloaded once)."""
    if profile.smoke() and profile.has("smoke_tokenizer"):
        return profile.path("smoke_tokenizer")
    if profile.has("starcoder19m_runs"):
        return profile.path("starcoder19m_runs") / "plain-s1337/snap100"
    return TOKENIZER


def run(arm, seed):
    recipe = STARCODER_SMALL.but(seed=seed)
    treatment, file = STREAMS[arm]
    source = _smoke_source() if profile.smoke() else profile.path("codeparrot_clean")
    folder = starcoder_streams(seed, treatment, str(source), VAL_MOD if not profile.smoke() else 8)
    stream = TokenStream(folder / file, dtype="uint16")
    stream.header["vocab_size"] = VOCAB
    if profile.smoke():
        recipe = recipe.but(total_steps=2, batch_tokens=None, batch_sequences=2, micro_batch=1,
                            context=64, precision="fp32", warmup_steps=1)
    train.from_scratch("gpt_bigcode-19m", stream, recipe=recipe)
    stored = [i for i in runs.require_current().config["inputs"] if i["kind"] == "models"][-1]
    history = json.loads((Path(stored["path"]) / "history.json").read_text())
    view = _model_view(Path(stored["path"]) / history["final_snapshot"])
    final = history["records"][-1] if history["records"] else {}
    results.add("checkpoint.csv", arm=arm, seed=seed, snapshot=str(view), store_item=stored["path"],
                steps=history["steps"], final_loss=final.get("loss"))
    results.save("loss.csv", [dict(arm=arm, seed=seed, **r) for r in history["records"]])


def _model_view(snapshot):
    """The snapshot plus the tokenizer files, as the original evaluators expect a model folder."""
    view = results.folder() / "model"
    view.mkdir(exist_ok=True)
    for source in snapshot.iterdir():
        (view / source.name).symlink_to(source.resolve())
    tokenizer = _tokenizer()
    if tokenizer == TOKENIZER:
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(TOKENIZER).save_pretrained(view)
    else:
        for name in ("tokenizer.json", "tokenizer_config.json"):
            (view / name).symlink_to((tokenizer / name).resolve())
    return view


@stored("tokens", version=1)
def starcoder_streams(seed, treatment, source, val_mod, *, out):
    """The October token streams of one seed and treatment, made by the original workers.

    Same steps as strict.py prepare_starcoder (which writes into the October run folder, so it
    is not called): the original prep.py process_file on every codeparrot-clean shard in file
    order, all documents kept (SUBSET_MOD 1), 1 in val_mod to validation, parts merged in order.
    """
    import shutil
    import multiprocessing as mp
    sys.path.insert(0, str(PREP))
    import prep as P                      # noqa: E402  (original worker, unchanged)
    P.MODEL = str(_tokenizer())
    P.CO.SUBSET_MOD, P.CO.VAL_MOD = 1, val_mod
    files = sorted(Path(source).glob("file-*.json.gz"))
    keys = ("train_plain", "train_rename", "val_plain", "val_rename")
    (out / "parts").mkdir(parents=True, exist_ok=True)
    jobs = [(i, str(f), 0) for i, f in enumerate(files)]
    # Each shard is independent (its own name generator and RNG, seeded by seed and shard index) and
    # writes its stats file last, so shards finished by an interrupted job are kept, not redone.
    todo = [j for j in jobs if not (out / "parts" / f"stats_{j[0]:03d}.json").exists()]
    workers = max(1, min(len(os.sched_getaffinity(0)), len(todo) or 1))
    with mp.get_context("fork").Pool(workers, initializer=P._init,
                                     initargs=(str(out), len(files), seed, treatment, .5)) as pool:
        list(pool.imap_unordered(P.process_file, todo))
    stats = []
    for key in keys:                      # identical ordered merge
        with open(out / f"{key}.bin", "wb") as merged:
            for i, _, _ in jobs:
                part = out / "parts" / f"{key}_{i:03d}.bin"
                with part.open("rb") as f:
                    shutil.copyfileobj(f, merged, 8 << 20)
                part.unlink()
    for i, _, _ in jobs:
        stats.append(json.loads((out / "parts" / f"stats_{i:03d}.json").read_text()))
    shutil.rmtree(out / "parts")
    (out / "manifest.json").write_text(json.dumps(dict(seed=seed, treatment=treatment, subset_mod=1, val_mod=val_mod,
        mix_frac=.5 if treatment == "halfvar" else None, n_shards=len(files), src=source, per_file=stats,
        tokens={k: (out / f"{k}.bin").stat().st_size // 2 for k in keys}), indent=1))


def _smoke_source():
    """One codeparrot-clean-shaped shard made from the 200 fixture documents."""
    import gzip
    folder = profile.path("other_models_work") / "datasets/codeparrot/smoke-shards"
    if not (folder / "file-000000000001.json.gz").exists():
        folder.mkdir(parents=True, exist_ok=True)
        rows = (profile.path("other_models_work") / "datasets/codeparrot/data/codeparrot.jsonl").read_text().splitlines()
        with gzip.open(folder / "file-000000000001.json.gz", "wt") as f:
            for line in rows:
                f.write(json.dumps(dict(content=json.loads(line)["code"])) + "\n")
    return folder


def summarize():
    table = results.read("checkpoint.csv", which="smoke" if profile.smoke() else "latest")
    print(table.to_string())
    if not profile.smoke() and profile.has("starcoder19m_runs"):      # final training loss against the October runs (history.json)
        rows = []
        for _, r in table.iterrows():
            old = json.loads((profile.path("starcoder19m_runs") / f"{r.arm}-s{r.seed}" / "history.json").read_text())
            rows.append(dict(arm=r.arm, seed=r.seed, final_loss=r.final_loss, october_train_loss=old[-1]["train_loss"], october_val_loss=old[-1]["val_loss"]))
        results.save("check_against_october.csv", rows)


if __name__ == "__main__":
    cli(run, grid=dict(arm=ARMS, seed=SEEDS), summarize=summarize,
        resources=dict(gpus=1, hours=4, cpus=12, memory="64G"))

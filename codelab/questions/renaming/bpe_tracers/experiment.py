"""With a subword (BPE-4096) tokenizer, where does a renamed trace first go wrong? (ICLR App. E.4)

Our TinyTracer-BPE models (0.1% diversity, seeds 1-3; 1% seed 1) are scored teacher-forced on
2,048 renamed test traces; each failure's first wrong token is classed (name end, first piece of
a name, ...). See README.md.
"""
import json
import shutil
import subprocess

import pandas as pd
import torch

from codelab import cli, legacy, models, profile, results

CHECKPOINTS = ["ckpt_p0.1sb@checkpoint_1.00", "ckpt_p0.1sb_s2@checkpoint_1.33",
               "ckpt_p0.1sb_s3@checkpoint_1.33", "ckpt_p1sb@checkpoint_1.29"]   # the printed rows
IMPLEMENTATIONS = ["reference", "legacy"]
# reference: work/dec_mech.json["d0"], written by tiny_scale/repro/decmech.py d0 in November
# legacy:    decmech.py d0 re-run on the archived checkpoint (tinypy_work/ckpt_*.tar.zst)
CLASSES = ["code_name_end", "code_name_first", "code_name_inner", "state_name_end",
           "state_name_first", "state_name_inner", "value", "struct"]
N = 2048
# Trained before data_p0.1sb was built again (18 Nov): its tokenizer and test files are in the archive.
ORIGINAL_DATA = {"ckpt_p0.1sb": "data_p0.1sb.tar.zst"}


def run(checkpoint, implementation):
    run_name, snapshot = checkpoint.split("@")
    data = profile.path("tinypy_work") / f"data_{run_name.split('_')[1]}"    # data_p0.1sb / data_p1sb
    if implementation == "reference":
        d0 = json.loads((profile.path("tinypy_work") / "dec_mech.json").read_text())["d0"][checkpoint]
    else:
        folder = results.folder() / run_name
        folder.mkdir()
        if run_name in ORIGINAL_DATA and not profile.smoke():
            archive = profile.path("tinypy_work") / ORIGINAL_DATA[run_name]
            subprocess.run(f"zstd -dc {archive} | tar -x -C {folder}", shell=True, check=True)
            data = folder / data.name
        pth = folder / f"{snapshot}.pth"
        if profile.smoke():      # a random model of the same shape: tests the plumbing only
            torch.save(models.new("tinytracer-21m", vocab_size=4096, seed=0).state_dict(), pth)
        else:                    # extract one checkpoint from the archive (system tar lacks --zstd)
            archive = profile.path("tinypy_work") / f"{run_name}.tar.zst"
            subprocess.run(f"zstd -dc {archive} | tar -x -C {results.folder()} {run_name}/{snapshot}.pth",
                           shell=True, check=True)
        out = results.folder() / "dec_mech.json"
        limit = ["--limit", 4, "--write-smoke", "--threads", 2] if profile.smoke() else []
        legacy.run(profile.path("tinypy_repro") / "decmech.py",
                   ["d0", "--ckpt", pth, "--data", data, "--n", N, "--out", out, *limit], name="decmech")
        d0 = json.loads(out.read_text())["d0"][checkpoint]
        shutil.rmtree(folder)
    for split in ("id", "rv"):
        shares = d0[split]["first_error_token_level"]["shares"]
        results.add("first_error.csv", checkpoint=checkpoint, implementation=implementation, split=split,
                    n_traces=d0[split]["n_traces"], n_failed=d0[split]["n_failed"],
                    hard_tf=d0[split]["hard_tf"]["rate"],
                    **{c: shares.get(c, {}).get("rate") for c in CLASSES})


def summarize():
    d = results.read("first_error.csv", which="smoke" if profile.smoke() else "latest")
    rv = d[d.split == "rv"]
    results.save("bpe_first_error.csv", rv)
    ranges = rv.groupby("implementation")[["code_name_end", "code_name_first"]].agg(["min", "max"])
    ranges.columns = ["_".join(c) for c in ranges.columns]
    results.save("bpe_ranges.csv", ranges.reset_index())
    print(rv[["implementation", "checkpoint", "n_failed", "code_name_end", "code_name_first"]].to_string())
    print(ranges.to_string())


if __name__ == "__main__":
    cli(run, grid=dict(checkpoint=CHECKPOINTS, implementation=IMPLEMENTATIONS), summarize=summarize,
        resources=dict(gpus=1, hours=1))

"""Shared by largescale/pretrained_zero_shot (ICLR-30) and largescale/qwen_cpt_1e4 (ICLR-31): our
evaluation of pretrained code models, run unchanged through codelab.legacy with Python 3.10 / torch 2.5.1
(py310_env), as the stored outputs in runs/analysis/qwen/:

    kind "t4":   runs/analysis/code/table4_items.py   (Table 4 tasks, student's decmech, per item; bf16 on CUDA)
    kind "mech": runs/analysis/code/qwen_mech.py      (port of the E.2 head analyses to grouped-query attention)

Profile paths: analysis_code, analysis_qwen (stored outputs), m158_eval_corpus (WHYSCALE_CACHE), py310_python,
meanabl45_root (its cache/hf and cache/xdg are HF_HOME and XDG_CACHE_HOME).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from codelab import legacy, profile, results


def env():
    return dict(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="8",
                HF_HUB_OFFLINE="1", PYTHONPATH="", WHYSCALE_CACHE=str(profile.path("m158_eval_corpus")),
                HF_HOME=str(profile.path("meanabl45_root") / "cache/hf"),
                XDG_CACHE_HOME=str(profile.path("meanabl45_root") / "cache/xdg"),
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")


def run_kind(model, tag, kind, t4_args=(), mech_args=()):
    """One evaluation; outputs <tag>.{json,npz} (+ _cloze_items.json) land in the run folder."""
    import os
    import torch
    profile.require_gpu()
    (results.folder() / "gpu.json").write_text(json.dumps({"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                                                           "gpu": torch.cuda.get_device_name(0)}))
    out = results.folder()
    if kind == "t4":
        args = ["--model", model, "--out", out, "--tag", tag, *t4_args]
        if profile.smoke():
            args += ["--tasks", "idrep"]
        legacy.run(profile.path("analysis_code") / "table4_items.py", args=args, env=env(),
                   python=str(profile.path("py310_python")), name=tag)
    else:
        args = ["--model", model, "--out", out, "--tag", tag, *mech_args] + (["--limit", "40"] if profile.smoke() else [])
        legacy.run(profile.path("analysis_code") / "qwen_mech.py", args=args, env=env(),
                   python=str(profile.path("py310_python")), name=tag)


def _clean(d, parent=None):
    if isinstance(d, dict):
        return {k: _clean(v, k) for k, v in d.items()
                if k not in ("model", "minutes", "when") and not (parent == "provenance" and k == "time")}
    if isinstance(d, list):
        return [_clean(v, parent) for v in d]
    return d


def latest_outputs(question=None):
    """{file name: path} of the outputs (<tag>.json/.npz, cloze items) of the latest non-smoke cells."""
    latest = {}
    for folder in results.run_folders(question=question):
        if folder.name.endswith("_smoke") or "summary" in folder.name:
            continue
        for f in folder.glob("*"):
            if f.suffix in (".json", ".npz") and f.name not in ("config.json", "gpu.json"):
                latest[f.name] = f
    return latest


def compare_outputs():
    """R0: every output file of the latest non-smoke cells equal to runs/analysis/qwen/<same name>."""
    latest = latest_outputs()
    rows = []
    stored = profile.path("analysis_qwen")
    for name, f in sorted(latest.items()):
        ref = stored / name
        if not ref.exists():
            rows.append(dict(file=name, identical_to_stored=None, note="no stored file"))
            continue
        if f.suffix == ".npz":
            a, b = np.load(f, allow_pickle=True), np.load(ref, allow_pickle=True)
            same = sorted(a.files) == sorted(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files)
        else:
            same = _clean(json.loads(f.read_text())) == _clean(json.loads(ref.read_text()))
        rows.append(dict(file=name, identical_to_stored=bool(same), note=""))
    table = pd.DataFrame(rows)
    results.save("check_against_stored.csv", table)
    print(table.to_string())
    return table


# ---- printed aggregates -------------------------------------------------------------------------------
STORED_DOC = "ROUND2_extras.md"      # in runs/analysis (profile analysis_qwen's parent)


def p3(x):
    """.776 style (3 decimals, no leading zero), as printed."""
    return f"{x:.3f}".replace("0.", ".", 1)


def s3(x):
    """+.059 / -.002 style, as printed (the printed tables use a typographic minus)."""
    return ("+" if x >= 0 else "\u2212") + p3(abs(x))


def check_printed(rows, name="check_against_paper.csv"):
    """rows: dicts with item, source (file:line), printed, computed. Saves and prints the comparison."""
    import re
    num = re.compile(r"[+\u2212-]?\d*\.\d+")

    def status(printed, computed):
        if printed == computed:
            return "identical"
        a = [float(x.replace("\u2212", "-")) for x in num.findall(printed)]
        b = [float(x.replace("\u2212", "-")) for x in num.findall(computed)]
        if len(a) == len(b) and a and max(abs(x - y) for x, y in zip(a, b)) <= 0.001 + 1e-9:
            return "last digit (rounding; see full)"
        return "DIFFERENT"
    table = pd.DataFrame(rows)
    if "full" not in table:
        table["full"] = ""
    table["status"] = [status(p, c) for p, c in zip(table.printed, table.computed)]
    results.save(name, table)
    print(table.to_string())
    return table


def round2():
    """Table 12: runs/analysis/code/analyze_round2.py, unchanged, on a mirror of runs/analysis whose qwen/ holds
    this CodeLab's outputs (pretrained_zero_shot + qwen_cpt_1e4). The 158M folders of the mirror (table4_items,
    table4_new) are the stored ones: the 158M seeds 1340-1342 are not reproduced (out of scope), and sharing the
    stored 158M inputs keeps the script's single bootstrap stream (default_rng(0), 158M contrasts first)
    identical, so the Qwen rows can be compared exactly. Returns the rebuilt contrasts table."""
    stored = profile.path("analysis_qwen").parent
    mirror = results.folder() / "rb_mirror"
    (mirror / "qwen").mkdir(parents=True, exist_ok=True)
    files = {**latest_outputs("largescale/pretrained_zero_shot"), **latest_outputs("largescale/qwen_cpt_1e4")}
    for name, f in files.items():
        link = mirror / "qwen" / name
        if not link.exists():
            link.symlink_to(f)
    for d in ("table4_items", "table4_new"):
        if not (mirror / d).exists():
            (mirror / d).symlink_to(stored / d)
    out = results.folder() / "round2_results"
    legacy.run(Path(__file__).resolve().parent / "round2_on_mirror.py",
               args=[profile.path("analysis_code") / "analyze_round2.py", mirror, out],
               env=env(), python=str(profile.path("m158_env_python")), name="analyze_round2")
    new = pd.read_csv(out / "round2_table4_contrasts.csv", dtype=str, keep_default_na=False)
    ref = pd.read_csv(stored / "round2_results" / "round2_table4_contrasts.csv", dtype=str, keep_default_na=False)
    rows = []
    for (_, a), (_, b) in zip(new.iterrows(), ref.iterrows()):
        if not b.contrast.startswith("Qwen"):
            continue
        rows.append(dict(contrast=b.contrast, task=b.task, N=b.N, identical_to_stored=bool((a == b).all())))
    assert len(new) == len(ref), (len(new), len(ref))
    check = pd.DataFrame(rows)
    results.save("check_round2_against_stored.csv", check)
    print(check.to_string())
    return pd.read_csv(out / "round2_table4_contrasts.csv")

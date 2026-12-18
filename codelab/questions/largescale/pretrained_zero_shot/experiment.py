"""Pretrained code models evaluated zero-shot on the paper's three tasks and the head analyses (ICLR Sec 4.5
paragraph + App F.1 Table 11, ICLR-30): Qwen2.5-Coder-0.5B / 1.5B and StarCoder2-3B, no training.
Original analysis scripts unchanged through codelab.legacy (Python 3.10 / torch 2.5.1). See README.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import legacy_qwen as Q  # noqa: E402
from codelab import cli  # noqa: E402

MODELS = {"qwen05": "Qwen/Qwen2.5-Coder-0.5B", "qwen15": "Qwen/Qwen2.5-Coder-1.5B", "sc2_3b": "bigcode/starcoder2-3b"}
MECH_ARGS = {"qwen05": [], "qwen15": ["--skip-mean"], "sc2_3b": ["--skip-mean", "--dtype", "float32"]}
# as stored: qwen05 has the full mean-ablation curve, qwen15 and sc2_3b an empty one (JSON mean_curve, dtype)
T4_ARGS = {"qwen05": ["--vmloc-batch", "32"], "qwen15": ["--vmloc-batch", "16"], "sc2_3b": ["--vmloc-batch", "32"]}
# as launched on 7 Nov (run_partA.sh command lines); another batch size changes 4-20 of 1,600 vmloc items (bf16)


def run(model, kind):
    Q.run_kind(MODELS[model], f"{model}_{kind}", kind, t4_args=T4_ARGS[model], mech_args=MECH_ARGS[model])


def summarize():
    """R0 on the raw outputs, then the printed aggregates (ICLR App F.1 Table 11 = ROUND2_extras.md
    section 2) rebuilt from this CodeLab's outputs with our own earlier 7-9 Nov computations."""
    Q.compare_outputs()
    Q.check_printed(table11_rows())


def table11_rows():
    import json
    import numpy as np
    files = Q.latest_outputs()
    missing = [f"{m}_{k}" for m in ("qwen05", "qwen15", "sc2_3b") for k in ("t4.json", "t4.npz") if f"{m}_{k}" not in files]
    if missing:                       # e.g. a --smoke run, which does not compute Table 4 for every model
        from codelab import results
        raise results.NoRuns(f"Table 11 needs {', '.join(missing)}; run all cells first")
    doc = Q.STORED_DOC
    p3, rows = Q.p3, []

    def add(item, line, printed, computed, full=""):
        rows.append(dict(item=item, source=f"{doc}:{line}", printed=printed, computed=computed, full=str(full)))

    # accuracy on original code -> 8 variables renamed (share of originally correct items still correct)
    printed = {"qwen05": (86, ".776 \u2192 .678 (82 %)", ".968 \u2192 .695 (71 %)", ".622 \u2192 .556"),
               "qwen15": (87, ".820 \u2192 .736 (85 %)", ".983 \u2192 .778 (79 %)", ".673 \u2192 .602"),
               "sc2_3b": (88, ".841 \u2192 .763 (87 %)", ".983 \u2192 .818 (83 %)", ".673 \u2192 .613")}
    for m, (line, pi, pv, pc) in printed.items():
        d = json.loads(files[f"{m}_t4.json"].read_text())
        z = np.load(files[f"{m}_t4.npz"])
        f = lambda k: d[k][0] / d[k][1]
        a0, a8 = z["idrep_N0"], z["idrep_N8"]
        ok = (a0 >= 0) & (a8 >= 0)
        ri = ((a0 == 1) & (a8 == 1) & ok).sum() / ((a0 == 1) & ok).sum()
        v0, v8 = z["vmloc_N0"].astype(bool), z["vmloc_N8"].astype(bool)
        rv = (v0 & v8).sum() / v0.sum()
        cs = d["cloze_summary"]
        i0, i8, m0, m8 = f("idrep_N0_accuracy"), f("idrep_N8_accuracy"), f("vmloc_N0_localization"), f("vmloc_N8_localization")
        c0, c8 = cs["N0_accuracy_safe"]["rate"], cs["N8"]["accuracy_safe"]
        add(f"T11 {m} identifier", line, pi, f"{p3(i0)} \u2192 {p3(i8)} ({100 * ri:.0f} %)", f"{i0:.6f} {i8:.6f} {ri:.6f}")
        add(f"T11 {m} misuse", line, pv, f"{p3(m0)} \u2192 {p3(m8)} ({100 * rv:.0f} %)", f"{m0:.6f} {m8:.6f} {rv:.6f}")
        add(f"T11 {m} cloze", line, pc, f"{p3(c0)} \u2192 {p3(c8)}", f"{c0:.6f} {c8:.6f}")

    # where renaming-induced errors start; error types; copy score; forced attention
    mech = {m: (json.loads(files[f"{m}_mech.json"].read_text()), np.load(files[f"{m}_mech.npz"]))
            for m in ("qwen05", "qwen15", "sc2_3b")}
    start, ends = [], []
    for m, (j, z) in mech.items():
        sel = z["identity__base__full"].astype(bool) & (z["identity__loc"] == 0) & (z["samelen__loc"] > 0)
        loc = z["samelen__loc"][sel]
        start.append(f"{100 * (loc == 1).mean():.1f} % (n = {sel.sum():,})")
        ends.append(((loc == 3).sum(), len(loc)))
    add("first token share qwen05 / qwen15 / sc2_3b", 93, "98.9 % (n = 1,437) / 99.5 % (n = 1,241) / 98.7 % (n = 1,586)",
        " / ".join(start))
    # printed at one decimal: sc2_3b has 2/1,586 = 0.13 %, which prints as 0.1 %
    add("end-of-name share, rounded to 0.1 %, <= 0.1 %", 93, "True",
        str(all(round(100 * a / n, 1) <= 0.1 for a, n in ends)), " ".join(f"{a}/{n}" for a, n in ends))
    cp = lambda m: "%s / %s" % tuple(p3(mech[m][0]["fig7a"][v]["highest_top5_halfB"]) for v in ("identity", "samelen"))
    add("copy score ID / OOD qwen05", 99, ".440 / .411", cp("qwen05"))
    add("copy score ID / OOD qwen15", 99, ".644 / .484", cp("qwen15"))
    add("copy score ID / OOD sc2_3b", 113, ".525 / .432", cp("sc2_3b"))
    curve = {r["k"]: r for r in mech["qwen05"][0]["mean_curve"]}
    for k, line, pr in ((3, 101, ".678 | .634 | .643"), (6, 102, ".632 | .602 | .638"),
                        (12, 103, ".543 | .536 | .635"), (15, 104, ".570 | .543 | .584")):
        r = curve[k]
        add(f"qwen05 mean ablation OOD first k={k}", line, pr, " | ".join(
            p3(x) for x in (r["copy_ood_first"], np.mean(r["matched_ood_first_draws"]), np.mean(r["unmatched_ood_first_draws"]))))

    def forced(m, k):
        z = mech[m][1]
        fail = z["identity__base__first"].astype(bool) & ~z["samelen__base__first"].astype(bool)
        return fail, " | ".join(p3(z[f"samelen__{c}1_k{k}__first"][fail].mean()) for c in ("copy", "rand", "other"))

    def whole(m, k):
        z = mech[m][1]
        b = z["samelen__base__full"].astype(bool)
        x = z[f"samelen__copy1_k{k}__full"].astype(bool)
        return (f"{p3(b.mean())} \u2192 {p3(x.mean())} (repaired {(~b & x).sum():,}/{(~b).sum():,}; "
                f"newly broken {(b & ~x).sum():,}/{b.sum():,})")

    fail, fa = forced("qwen05", 12)
    add("qwen05 forced attention k=12 copy | matched | other", 107, "n = 1,484: .881 | .524 | .015", f"n = {fail.sum():,}: {fa}")
    add("qwen05 whole identifier k=12 copy heads", 108, ".654 \u2192 .925 (repaired 2,691/3,245; newly broken 145/6,136)",
        whole("qwen05", 12))
    fail, fa3 = forced("sc2_3b", 3)
    add("sc2_3b forced attention k=3", 115, "n = 1,629: .687 | .052 | .015", f"n = {fail.sum():,}: {fa3}")
    add("sc2_3b forced attention k=12", 116, ".719 | .001 | .013", forced("sc2_3b", 12)[1])
    add("sc2_3b whole identifier k=3 copy heads", 117, ".750 \u2192 .884 (repaired 2,031/3,326; newly broken 250/10,002)",
        whole("sc2_3b", 3))
    j, z = mech["sc2_3b"]
    add("sc2_3b functions / half-B items", 112, "1,958 / 13,328", f"{j['n_functions']:,} / {j['n_items_splitB']:,}")
    for m, line, pr in (("qwen05", 110, ".40 / .24 / .16 / .19"), ("sc2_3b", 119, ".36 / .24 / .15 / .24")):
        j, z = mech[m]
        fail = z["identity__base__first"].astype(bool) & ~z["samelen__base__first"].astype(bool)
        t = z["samelen__tax"][fail]
        cls = j["taxonomy_classes"]
        share = [(t == cls.index(c)).mean() for c in ("other_var_first", "keyword_or_builtin", "punct_or_literal", "other_identifier")]
        add(f"{m} error types other var / kw-builtin / punct-literal / other id", line, pr,
            " / ".join(f"{x:.2f}".replace("0.", ".", 1) for x in share), " ".join(f"{x:.4f}" for x in share))
    return rows


if __name__ == "__main__":
    cli(run, grid=dict(model=list(MODELS), kind=["t4", "mech"]), summarize=summarize,
        resources=dict(gpus=1, hours=5, cpus=8, memory="64G"))

"""Continued pre-training of Qwen2.5-Coder-0.5B, plain vs renamed code, LR 1e-4, 900M tokens, 3 seeds (ICLR App F.2
Table 12, ICLR-31, and its mechanistic follow-up): Table 4 tasks and head analyses of the stored CPT models
(<store>/cpt_qwen/main_<arm>_s<seed>). Original analysis scripts unchanged through codelab.legacy
(Python 3.10 / torch 2.5.1), with the arguments of code/eval_dispatch.sh. See README.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import legacy_qwen as Q  # noqa: E402
from codelab import cli, profile, results  # noqa: E402

ARMS = ["plain", "halfvar"]
SEEDS = [1337, 1338, 1339]


def run(arm, seed, kind):
    t = f"main_{arm}_s{seed}"
    Q.run_kind(str(profile.path("cpt_qwen_1e4") / t), f"cpt_{t}_{kind}", kind,
               t4_args=["--vmloc-batch", "32"], mech_args=["--mean-ks", "3,12"])


def summarize():
    """R0 on the raw outputs; Table 12 rebuilt by analyze_round2.py (unchanged) and compared with the stored
    contrasts and the printed values; the mechanistic follow-up rebuilt and compared line by line
    with the block stored in runs/analysis/ROUND2_NOTES.md."""
    Q.compare_outputs()
    t = Q.round2()
    rows = table12_rows(t) + reb6_rows()
    Q.check_printed(rows)


def _row(t, contrast, task, N):
    r = t[(t.contrast == contrast) & (t.task == task) & (t.N == N)]
    assert len(r) == 1, (contrast, task, N)
    return r.iloc[0]


def _ci(r, seeds=False):
    out = f"{Q.s3(r.diff_mean)} [{Q.s3(r.ci_lo)}, {Q.s3(r.ci_hi)}]"
    if seeds:
        out += " (" + " ".join(Q.s3(float(x.split(":")[1].split("[")[0])) for x in r.per_seed.split()) + ")"
    return out


def table12_rows(t):
    """Printed values of ROUND2_extras.md section 3 (= App F.2 Table 12) from the rebuilt contrasts."""
    doc = Q.STORED_DOC
    hv, pb, hb = "Qwen0.5B CPT halfvar - CPT plain", "Qwen0.5B CPT plain - base", "Qwen0.5B CPT halfvar - base"
    printed = {("idrep", 140): ("\u2212.002 [\u2212.006, +.002]", "+.059 [+.035, +.082] (+.062 +.067 +.048)"),
               ("vmloc", 141): ("\u2212.003 [\u2212.012, +.006]", "+.060 [+.042, +.077] (+.059 +.067 +.053)"),
               ("cloze", 142): ("\u2212.000 [\u2212.017, +.016]", "+.022 [+.003, +.041] (+.016 +.030 +.019)")}
    rows = []
    for (task, line), (p0, p8) in printed.items():
        for N, pr in ((0, p0), (8, p8)):
            r = _row(t, hv, task, N)
            rows.append(dict(item=f"T12 {task} N={N} halfvar-plain", source=f"{doc}:{line}", printed=pr,
                             computed=_ci(r, seeds=N == 8), full=f"{r.diff_mean:+.7f} [{r.ci_lo:+.7f}, {r.ci_hi:+.7f}] {r.per_seed}"))
    means = {("idrep", 0, 146): ".776 / .766 / .764", ("idrep", 8, 146): ".678 / .642 / .700",
             ("vmloc", 0, 147): ".967 / .960 / .957", ("vmloc", 8, 147): ".695 / .665 / .725",
             ("cloze", 8, 148): ".556 / .533 / .555"}
    for (task, N, line), pr in means.items():
        a, b = _row(t, pb, task, N), _row(t, hv, task, N)
        rows.append(dict(item=f"T12 mean acc {task} N={N} base/plain/halfvar", source=f"{doc}:{line}", printed=pr,
                         computed=f"{Q.p3(a.acc_a)} / {Q.p3(a.acc_b)} / {Q.p3(b.acc_b)}",
                         full=f"{a.acc_a:.7f} / {a.acc_b:.7f} / {b.acc_b:.7f}"))
    rows.append(dict(item="control plain-base idrep N=8", source=f"{doc}:149", printed="\u2212.037 [\u2212.050, \u2212.024]",
                     computed=_ci(_row(t, pb, "idrep", 8))))
    for task, pr in (("vmloc", "\u2212.030"), ("cloze", "\u2212.023")):
        rows.append(dict(item=f"control plain-base {task} N=8", source=f"{doc}:149", printed=pr,
                         computed=Q.s3(_row(t, pb, task, 8).diff_mean)))
    for task, pr in (("idrep", "+.022"), ("vmloc", "+.030")):
        rows.append(dict(item=f"halfvar-base {task} N=8", source=f"{doc}:149", printed=pr,
                         computed=Q.s3(_row(t, hb, task, 8).diff_mean)))
    return rows


def reb6_lines():
    """The head-analysis summary (8 Nov; printed into ROUND2_NOTES.md:125-138), same code, read
    from this CodeLab's qwen_mech outputs."""
    import json
    import math
    import statistics as st
    import numpy as np
    files = Q.latest_outputs()
    T = 4.302652729911275

    def ci(x):
        m = st.mean(x); s = st.stdev(x); h = T * s / math.sqrt(len(x))
        return '%+.3f [%+.3f, %+.3f] (%s)' % (m, m - h, m + h, ' '.join('%+.3f' % v for v in x))
    R = {}
    for arm in ('plain', 'halfvar'):
        for s in SEEDS:
            R[(arm, s)] = (json.loads(files[f'cpt_main_{arm}_s{s}_mech.json'].read_text()),
                           np.load(files[f'cpt_main_{arm}_s{s}_mech.npz']))
    L = ['### Part B head analysis, 3 seeds (qwen/cpt_main_*_mech.*); paired halfvar - plain unless stated']
    for arm in ('plain', 'halfvar'):
        v = [R[(arm, s)][0]['fig7a']['samelen']['highest_top5_halfB'] for s in SEEDS]
        i = [R[(arm, s)][0]['fig7a']['identity']['highest_top5_halfB'] for s in SEEDS]
        L.append('- copy score %s: ID %.3f±%.3f OOD %.3f±%.3f' % (arm, st.mean(i), st.stdev(i), st.mean(v), st.stdev(v)))
    d = [R[('halfvar', s)][0]['fig7a']['samelen']['highest_top5_halfB'] - R[('plain', s)][0]['fig7a']['samelen']['highest_top5_halfB'] for s in SEEDS]
    L.append('- copy score OOD halfvar - plain: ' + ci(d))
    for v in ('identity', 'samelen'):
        d = [R[('halfvar', s)][1][f'{v}__base__first'].mean() - R[('plain', s)][1][f'{v}__base__first'].mean() for s in SEEDS]
        L.append('- first-token acc %s: plain %.3f halfvar %.3f; diff %s' % (
            v, st.mean(R[('plain', s)][1][f'{v}__base__first'].mean() for s in SEEDS),
            st.mean(R[('halfvar', s)][1][f'{v}__base__first'].mean() for s in SEEDS), ci(d)))
    for arm in ('plain', 'halfvar'):
        sh = []
        for s in SEEDS:
            z = R[(arm, s)][1]
            sel = z['identity__base__full'].astype(bool) & (z['identity__loc'] == 0) & (z['samelen__loc'] > 0)
            sh.append((z['samelen__loc'][sel] == 1).mean())
        L.append('- %s: renaming-induced errors starting at the first token: %s' % (arm, ' '.join('%.3f' % x for x in sh)))
    for k in (3, 12):
        g = {}
        for cond in ('base', 'copy', 'matched'):
            x = []
            for s in SEEDS:
                def acc(arm):
                    z = R[(arm, s)][1]
                    if cond == 'base':
                        return z['samelen__base__first'].mean()
                    if cond == 'copy':
                        return z[f'samelen__mean_copy_k{k}__first'].mean()
                    return np.mean([z[f'samelen__mean_matched_k{k}_d{d}__first'].mean() for d in range(10)])
                x.append(acc('halfvar') - acc('plain'))
            g[cond] = x
        L.append('- k=%d gap (renamed first token) none %s | copy-head ablation %s | layer-matched random %s | DiD copy-matched %s' % (
            k, ci(g['base']), ci(g['copy']), ci(g['matched']), ci([a - b for a, b in zip(g['copy'], g['matched'])])))
    for arm in ('plain', 'halfvar'):
        for k in (3, 12):
            r = []; q = []
            for s in SEEDS:
                z = R[(arm, s)][1]
                fail = z['identity__base__first'].astype(bool) & ~z['samelen__base__first'].astype(bool)
                r.append(z[f'samelen__copy1_k{k}__first'][fail].mean()); q.append(z[f'samelen__rand1_k{k}__first'][fail].mean())
            L.append('- forced attention %s k=%d: copy repairs %.3f, layer-matched random %.3f' % (arm, k, st.mean(r), st.mean(q)))
    return L


def reb6_rows():
    lines = reb6_lines()
    (results.folder() / "reb6_head_analysis.md").write_text("\n".join(lines) + "\n")
    stored = (profile.path("analysis_qwen").parent / "ROUND2_NOTES.md").read_text().splitlines()
    return [dict(item=f"Qwen head analysis line {i + 1}", source=f"ROUND2_NOTES.md:{125 + i}", printed=stored[124 + i], computed=line)
            for i, line in enumerate(lines)]


if __name__ == "__main__":
    cli(run, grid=dict(arm=ARMS, seed=SEEDS, kind=["t4", "mech"]), summarize=summarize,
        resources=dict(gpus=1, hours=2, cpus=8, memory="64G"))

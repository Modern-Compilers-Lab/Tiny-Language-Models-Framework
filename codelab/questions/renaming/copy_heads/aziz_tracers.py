"""Aziz's ICLR TinyTracers: checkpoints, test programs and failure probes.

Shared by the ICLR mechanism questions (renaming/copy_heads, forced_attention,
complete_trace_interventions, failure_location, diversity_sweep_iclr). They import it with
    sys.path.insert(0, str(Path(__file__).parents[1] / "copy_heads"))
LIBRARY CANDIDATE: load_tracer (Aziz's shard files hold {"model": state_dict, "config": ...},
which models.load_legacy_checkpoint does not read), test_programs and failure_probes.

    model = load_tracer(0.5, 2345)                       # final checkpoint (shard023)
    ood = test_programs(0.5, "ood")                      # 5,120 renamed evaluation programs
    probes, id_probes = failure_probes(model, test_programs(0.5, "id"), ood)
"""
import random

import torch

from codelab import models, profile
from codelab.data.tinypy import legacy
from codelab.data.tokenizers import tinypy
from codelab.interp.methods import make_probes

SEEDS = [2345, 97346, 4089576]   # Aziz's three training seeds (paper: seeds 1, 2, 3)
EVAL_POOL = (8675309471923, 10240, 5120)  # seed, pool size, rows scored (dry_framework_new config.sh)
CURVE_POOL = (909091, 1024, 1024)         # the training-curve test sets of Fig. 2
TOKENIZER = tinypy(2)                     # Aziz's corrected tokenizer (whole-word 'if')


def checkpoint(pct, seed, shard=23):
    """Path of run_stage1_pct{pct}_seed{seed}/checkpoints/shard{NNN}.pt (shard 23 = final)."""
    return (profile.path("aziz_checkpoints") / f"run_stage1_pct{pct:g}_seed{seed}"
            / "checkpoints" / f"shard{shard:03d}.pt")


def load_tracer(pct, seed, shard=23):
    """The 21M TinyTracer trained at diversity pct% with `seed`, after shard+1 million programs.
    With --smoke: a tiny random tracer (no checkpoint needed)."""
    if profile.smoke():
        return models.new("tinytracer-21m", vocab_size=52, seed=seed % 1000, n_layer=2,
                          n_head=16, n_embd=64).eval()
    state = torch.load(checkpoint(pct, seed, shard), map_location="cpu", weights_only=False)
    state = state.get("model", state)
    model = models.new("tinytracer-21m", vocab_size=52)
    model.load_state_dict({k.replace("_orig_mod.", "").removeprefix("module."): v
                           for k, v in state.items()})
    return model.to(models_device()).eval()


def models_device():
    """cuda when a GPU is visible (lanes), else cpu: the evaluators run on the model's device."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def test_programs(pct, names, pool=EVAL_POOL):
    """Aziz's test programs, regenerated with his own generator (byte-identical, gate G-D1):
    names="id" uses training names at pct%, names="ood" the unseen names of the same
    skeletons (row i of both is the same program). pool: EVAL_POOL or CURVE_POOL."""
    seed, size, used = pool
    if profile.smoke():
        size = used = 8
    kind = "id" if names == "id" else "ood"
    ds = legacy.generate_skeleton(size, seed=seed, pct=pct, kind=kind,
                                  num_processes=2 if profile.smoke() else 64)
    return ds[:used]


def failure_probes(probe_model, id_programs, ood_programs, n=2048, seed=0):
    """Name-ending probes on renamed programs where `probe_model` (a 0.5% model) fails.

    A probe = the last letter of a name that occurred earlier (query), the delimiters after its
    earlier occurrences (keys), answer '='. Kept: probes the model gets wrong on the renamed
    program (it predicts a letter) and right on the original. At most n are kept (seeded).
    Returns (ood_probes, id_probes), aligned one to one.
    NOT identical to Aziz's build_copy_probes.py, which keeps one probe per failed program (its
    first divergence in greedy generation); the legacy implementation uses his probe files.
    """
    from codelab.interp.readouts import probe_logits
    ood = make_probes(ood_programs, TOKENIZER, "boundary")
    idp = make_probes(id_programs, TOKENIZER, "boundary")
    if len(ood) != len(idp):
        raise ValueError("ID and renamed probes do not align (names of different lengths?)")
    pred_ood = probe_logits(probe_model, ood).argmax(-1).tolist()
    pred_id = probe_logits(probe_model, idp).argmax(-1).tolist()
    letters = {TOKENIZER.ids[c] for c in "abcdefghijklmnopqrstuvwxyz"}
    keep = [i for i in range(len(ood))
            if pred_ood[i] in letters and pred_id[i] == idp[i].answer]
    if profile.smoke() and not keep:          # a random tiny model: keep everything
        keep = list(range(len(ood)))
    keep = sorted(random.Random(seed).sample(keep, min(n, len(keep))))
    return [ood[i] for i in keep], [idp[i] for i in keep]

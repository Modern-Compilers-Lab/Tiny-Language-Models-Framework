"""Activation patching and path patching, within one model or between two models.

The idea. Run a model on an input where it behaves one way (the recipient run) and overwrite
some component with the value it had in another run (the donor run): the model on a different
input (clean vs corrupted, classic activation patching) or a DIFFERENT MODEL with the same
architecture on the same input (paired-model exchange). If the metric moves to the donor's
value, the component carries the difference.

    recovered = (metric_patched - metric_recipient) / (metric_donor - metric_recipient)

1 means the component alone carries the whole difference, 0 nothing.

What to exchange is a list of hook points per component, so the same function does
  head outputs and MLPs   tiny_scale/repro/crossmed.py (`Comp`, D->C and C->D, `share`)
  pattern / value / both  tiny_scale/repro/crossattn.py (`Attn`): points .pattern / .value
  value exchange per query head under GQA (supp_code/pretrained/code/r2_attnx_q.py `attn`):
                          head{h}.value is head h's own copy of its kv group, so patching it
                          leaves the group's other heads alone
  residual by position    r2_attnx_q.py kind "res": L{l}.resid_pre with positions=mask

Path patching (Wang et al. 2022, IOI) isolates the DIRECT path sender -> receivers: the sender
takes its donor value, every other head is frozen at its recipient-run value, the receivers'
inputs are recorded, and only those are patched into a fresh recipient run.

    components = {f"L{l}.H{h}": [f"L{l}.attn.head{h}.output"] for l, h in all_heads(model)}
    table = patch_effects(model_c, model_d, ids, ids, components, metric)
"""
import pandas as pd

from ...models.hooks import record, run
from ..edits import Patch
from ..readouts import all_heads
from . import load_model


def head_components(model, part="output", mlps=True):
    """{name: [points]} with one component per head (its `part`) and, optionally, per MLP.

    Example:
        head_components(model, "value")        # value exchange, as in the 158M analyses
    """
    comps = {f"L{l}.H{h}": [f"L{l}.attn.head{h}.{part}"] for l, h in all_heads(model)}
    if mlps:
        L = max(l for l, _ in all_heads(model)) + 1
        comps.update({f"L{l}.MLP": [f"L{l}.mlp.out"] for l in range(L)})
    return comps


def patch_effects(recipient, donor, recipient_inputs, donor_inputs, components, metric,
                  positions=None):
    """Patch each component's points from the donor run into the recipient run.

    recipient / donor: models (the same model for clean-vs-corrupted patching); *_inputs: input
    ids or dicts; components: {name: [points]}; metric(logits) -> float; positions: restrict the
    patch to these token positions (see edits.position_mask).
    Returns one row per component: component, metric, recipient, donor, recovered.

    Example:
        # crossmed.py D->C: run C with D's head outputs, same renamed programs
        table = patch_effects(model_c, model_d, ids, ids, head_components(model_c), metric)
    """
    every = sorted({p for pts in components.values() for p in pts})
    donor_acts = record(donor, donor_inputs, every)
    m_recipient = metric(run(recipient, recipient_inputs))
    m_donor = metric(run(donor, donor_inputs))
    gap = m_donor - m_recipient
    rows = []
    for name, pts in components.items():
        edits = [Patch(p, donor_acts[p], positions) for p in pts]
        m = metric(run(recipient, recipient_inputs, edits=edits))
        rows.append(dict(component=name, metric=m, recipient=m_recipient, donor=m_donor,
                         recovered=(m - m_recipient) / gap if abs(gap) > 1e-12 else float("nan")))
    return pd.DataFrame(rows)


def path_patching(model, clean, corrupted, senders, receivers, metric, freeze_mlps=False):
    """Effect of the senders on the metric THROUGH the receivers only.

    1. record the senders' outputs on `clean` and every head output on `corrupted`;
    2. run on `corrupted` with the senders patched from clean and every other head frozen at its
       corrupted value (MLPs too if freeze_mlps); record the receivers (e.g. head queries,
       keys, values, or an L{l}.resid_pre);
    3. run on `corrupted` with only the receivers patched from step 2; read the metric.
    senders: points (e.g. "L0.attn.head1.output"); receivers: points.
    Returns one row: metric, corrupted, clean, recovered.

    Example:
        path_patching(model, clean_ids, corrupt_ids, ["L0.attn.head2.output"],
                      ["L1.attn.head0.query"], metric)
    """
    senders, receivers = list(senders), list(receivers)
    clean_acts = record(model, clean, senders)
    heads = [f"L{l}.attn.head{h}.output" for l, h in all_heads(model)]
    mlps = sorted({f"L{l}.mlp.out" for l, _ in all_heads(model)}) if freeze_mlps else []
    frozen = [p for p in heads + mlps if p not in senders]
    corrupt_acts = record(model, corrupted, frozen)
    step2 = [Patch(p, clean_acts[p]) for p in senders] + \
            [Patch(p, corrupt_acts[p]) for p in frozen]
    receiver_acts = record(model, corrupted, receivers, edits=step2)
    m = metric(run(model, corrupted, edits=[Patch(p, receiver_acts[p]) for p in receivers]))
    m_corrupt, m_clean = metric(run(model, corrupted)), metric(run(model, clean))
    gap = m_clean - m_corrupt
    return pd.DataFrame([dict(senders=" ".join(senders), receivers=" ".join(receivers), metric=m,
                              corrupted=m_corrupt, clean=m_clean,
                              recovered=(m - m_corrupt) / gap if abs(gap) > 1e-12
                              else float("nan"))])


def run_paired_exchange(recipient_path, donor_path, inputs, metric, part="output", mlps=True):
    """One call: exchange every head (`part`: output, pattern or value) and MLP from the donor
    model into the recipient model on the same inputs.

    Example:
        run_paired_exchange("runs/C", "runs/D", ids, lambda lg: accuracy(lg), part="value")
    """
    recipient, _ = load_model(recipient_path)
    donor, _ = load_model(donor_path)
    return patch_effects(recipient, donor, inputs, inputs,
                         head_components(recipient, part, mlps and part == "output"), metric)

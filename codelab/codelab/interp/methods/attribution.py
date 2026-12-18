"""Direct logit attribution per component, summarised over probes.

The idea. The final residual stream is a sum of what each component wrote (embedding, every
head, every MLP). Through the (frozen-scale) final norm and the unembedding, each piece adds a
definite amount to a logit difference, e.g. "write '=' rather than another letter". Components
with large positive values push the right answer; negative ones push the wrong one.

Reproduces tiny_scale/repro/interp.py `dla_margins`: at boundary probes, the margin of the
answer over the best competing token (there: the best letter), per head, per MLP, embedding and
bias, with the summary mean / n / frac_neg of cmd_analyze.

    table = attribution_table(model, probes, against=letter_ids)
"""
import pandas as pd
import torch

from ..readouts import logit_attribution, probe_batches, probe_logits
from . import load_model, make_probes


def attribution_table(model, probes, against=None, batch_size=16):
    """DLA of logit(answer) - logit(competitor) at every probe's query.

    against: None (competitor = the best other token of the unedited model), a set/list of
    token ids (competitor = the best of those, as dla_margins' best letter), or one id.
    Returns one row per component: component, mean, sd, frac_neg, n; plus "logit" (the real
    margin) and "residual" (logit minus the sum of all parts, ~0).

    Example:
        table = attribution_table(model, part_b, against=[tok.ids[c] for c in "abc...z"])
        table.sort_values("mean").head()
    """
    logits = probe_logits(model, probes, [], batch_size)
    answers = torch.tensor([p.answer for p in probes])
    if against is None:
        competitor = logits.scatter(1, answers.view(-1, 1), float("-inf")).argmax(-1)
    elif isinstance(against, int):
        competitor = torch.full_like(answers, against)
    else:
        ids = torch.tensor(sorted(against))
        competitor = ids[logits[:, ids].argmax(-1)]
    parts = {}
    device = next(model.parameters()).device
    for ids, chunk, index in probe_batches(probes, batch_size):
        dla = logit_attribution(model, ids.to(device), [p.query for p in chunk],
                                answers[index], competitor[index])
        for name, v in dla.items():
            parts.setdefault(name, []).append(v.cpu().double())
    parts = {k: torch.cat(v).numpy() for k, v in parts.items()}
    parts["residual"] = parts["logit"] - sum(v for k, v in parts.items() if k != "logit")
    return pd.DataFrame([dict(component=k, mean=float(v.mean()), sd=float(v.std()),
                              frac_neg=float((v < 0).mean()), n=len(v))
                         for k, v in parts.items()])


def run_attribution(model_path, records, tokenizer=None, kind="boundary", against=None):
    """One call: DLA table over the records' probes.

    Example:
        run_attribution(path, recs, tinypy(2), against=[tinypy(2).ids[c] for c in letters])
    """
    model, tok = load_model(model_path)
    return attribution_table(model, make_probes(records, tokenizer or tok, kind), against)

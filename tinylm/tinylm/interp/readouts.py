"""Readouts: turn activations into interpretable numbers (design §4.5.2, step 3).

    logits_at(logits, [5, 9])                         # (batch, vocab) at one position per row
    logit_diff(logits, [5, 9], correct, against)      # correct minus alternative (or best other)
    logit_lens(model, acts["L3.resid_post"])          # final norm + unembedding on any residual
    dla = logit_attribution(model, ids, [5, 9], correct)   # {"L1.head2": (batch,), ...}
    attention_to(acts["L2.attn.head0.pattern"], queries, keys)
    probe = fit_linear_probe(X, y)                    # logistic regression in torch

and for lists of Probes (positions.Probe): `probe_logits` runs them in batches, with edits that
may depend on the batch (e.g. forcing each probe's own key positions).
"""
from dataclasses import dataclass

import torch

from ..models import hooks
from ..models.hooks import head_counts, record, run      # head_counts: re-exported here


def all_heads(model):
    """[(layer, head), ...] for every attention head.

    Example:
        len(all_heads(model))      # n_layers * n_heads
    """
    L, H = head_counts(model)
    return [(l, h) for l in range(L) for h in range(H)]


def _rows(positions, batch, device):
    pos = torch.as_tensor(positions, device=device).long().view(-1)
    if pos.numel() == 1 and batch > 1:
        pos = pos.expand(batch)
    return torch.arange(batch, device=device), pos


def logits_at(logits, positions):
    """Logits (batch, vocab) at one position per row (an int, or one int per row).

    Example:
        logits_at(run(model, ids), [4, 7])
    """
    rows, pos = _rows(positions, logits.shape[0], logits.device)
    return logits[rows, pos]


def logit_diff(logits, positions, correct, against=None):
    """Logit of the correct token minus the logit of `against` (one id per row), or minus the
    best OTHER token when against is None (the 'ld' of supp_code r2_attnx_q.py `store`).

    Example:
        logit_diff(logits, [4, 7], correct=torch.tensor([3, 3]), against=torch.tensor([9, 9]))
    """
    x = logits_at(logits, positions).float()
    correct = torch.as_tensor(correct, device=x.device).long().view(-1, 1)
    c = x.gather(1, correct)[:, 0]
    if against is not None:
        return c - x.gather(1, torch.as_tensor(against, device=x.device).long().view(-1, 1))[:, 0]
    return c - x.scatter(1, correct, float("-inf")).max(-1).values


def _final_parts(model):
    a = hooks.ADAPTERS[hooks.family(model)]
    return model.get_submodule(a.final), model.get_submodule(a.logits)


def logit_lens(model, residual):
    """Read a residual-stream activation as if it were the last layer: final norm, then
    unembedding. residual: (..., d_model) -> (..., vocab).

    Example:
        acts = record(model, ids, ["L1.resid_post"])
        logit_lens(model, acts["L1.resid_post"]).argmax(-1)
    """
    norm, unembed = _final_parts(model)
    with torch.no_grad():
        return unembed(norm(residual.to(next(model.parameters()).dtype)))


def _norm_as_linear(norm, x):
    """The final norm with its scale frozen at the value it has for x: returns
    (f, bias) with norm(x) = f(x) + bias, f linear, so components can be read one by one."""
    w = getattr(norm, "weight", None)
    w = torch.ones(x.shape[-1], device=x.device) if w is None else w.float()
    b = getattr(norm, "bias", None)
    b = torch.zeros(x.shape[-1], device=x.device) if b is None else b.float()
    x = x.float()
    if isinstance(norm, torch.nn.LayerNorm):
        scale = (x.var(-1, unbiased=False, keepdim=True) + norm.eps).sqrt()
        return (lambda c: (c.float() - c.float().mean(-1, keepdim=True)) / scale * w), b
    if "RMSNorm" in type(norm).__name__:
        eps = getattr(norm, "eps", None) or getattr(norm, "variance_epsilon", None) or \
            torch.finfo(torch.float32).eps
        scale = (x.pow(2).mean(-1, keepdim=True) + eps).sqrt()
        return (lambda c: c.float() / scale * w), b
    raise ValueError(f"logit attribution does not know the final norm {type(norm).__name__}")


@torch.no_grad()
def logit_attribution(model, inputs, positions, correct, against=None, by_head=True):
    """Direct logit attribution: how much each component writes, directly, into the logit of
    `correct` (minus the logit of `against`) at one position per row.

    The final residual is the sum of the embedding, every head's contribution (output x its W_O
    columns + b_O / n_heads, hook point `.contribution`) and every MLP output. Freezing the final
    norm's scale at its actual value makes the readout linear, so the components add up:
        sum of all entries except "logit" == "logit" (the model's own logit or logit difference)
    "bias" holds the norm and unembedding biases. Values: tensors of shape (batch,).

    Example:
        dla = logit_attribution(model, ids, [6], correct=[eq_id], against=[letter_id])
        sorted(dla.items(), key=lambda kv: -kv[1].mean())[:5]
    """
    L, H = head_counts(model)
    pts = ["L0.resid_pre", f"L{L - 1}.resid_post", "logits"]
    for l in range(L):
        pts += [f"L{l}.attn.head{h}.contribution" for h in range(H)] if by_head else [
            f"L{l}.attn.out"]
        pts.append(f"L{l}.mlp.out")
    acts = record(model, inputs, pts)
    B = acts["logits"].shape[0]
    rows, pos = _rows(positions, B, acts["logits"].device)
    pick = lambda p: acts[p][rows, pos]

    norm, unembed = _final_parts(model)
    f, norm_bias = _norm_as_linear(norm, pick(f"L{L - 1}.resid_post"))
    W = unembed.weight.float()
    correct = torch.as_tensor(correct, device=W.device).long().view(-1).expand(B)
    direction = W[correct]
    ub = unembed.bias.float() if getattr(unembed, "bias", None) is not None else None
    bias = (norm_bias * direction).sum(-1) + (ub[correct] if ub is not None else 0)
    logit = pick("logits").float().gather(1, correct.view(-1, 1))[:, 0]
    if against is not None:
        against = torch.as_tensor(against, device=W.device).long().view(-1).expand(B)
        direction = direction - W[against]
        bias = (norm_bias * direction).sum(-1) + (ub[correct] - ub[against] if ub is not None
                                                  else 0)
        logit = logit - pick("logits").float().gather(1, against.view(-1, 1))[:, 0]
    read = lambda c: (f(c) * direction).sum(-1)

    out = {"embed": read(pick("L0.resid_pre"))}
    for l in range(L):
        if by_head:
            for h in range(H):
                out[f"L{l}.head{h}"] = read(pick(f"L{l}.attn.head{h}.contribution"))
        else:
            out[f"L{l}.attn"] = read(pick(f"L{l}.attn.out"))
        out[f"L{l}.mlp"] = read(pick(f"L{l}.mlp.out"))
    out["bias"] = bias if torch.is_tensor(bias) else torch.full_like(logit, float(bias))
    out["logit"] = logit
    return out


def attention_to(pattern, queries, keys):
    """Attention mass from one query position per row onto a set of key positions per row.
    pattern: (batch, queries, keys) of one head; keys: one list per row (or one list for all).

    Example:
        p = record(model, ids, ["L2.attn.head1.pattern"])["L2.attn.head1.pattern"]
        attention_to(p, queries=[9], keys=[[2, 5]])          # tensor([mass])
    """
    rows, q = _rows(queries, pattern.shape[0], pattern.device)
    keys = list(keys)
    if not keys or not isinstance(keys[0], (list, tuple, range)):
        keys = [keys] * pattern.shape[0]
    return torch.stack([pattern[b, q[b], list(k)].sum() if len(k) else pattern.new_zeros(())
                        for b, k in enumerate(keys)])


# ---------------------------------------------------------------------------------------------
# Probes in batches
# ---------------------------------------------------------------------------------------------
def probe_batches(probes, batch_size=32, pad_id=0):
    """Yield (input_ids, probes, their indices in `probes`) batches. Each sequence is cut after its query (a causal model
    never looks further) and right-padded, so no attention mask is needed and every position
    keeps its index.

    Example:
        for ids, chunk, index in probe_batches(probes, 16): ...
    """
    order = sorted(range(len(probes)), key=lambda i: probes[i].query)
    for s in range(0, len(order), batch_size):
        chunk = [probes[i] for i in order[s:s + batch_size]]
        T = max(p.query for p in chunk) + 1
        ids = torch.full((len(chunk), T), pad_id, dtype=torch.long)
        for r, p in enumerate(chunk):
            ids[r, :p.query + 1] = torch.as_tensor(p.ids[:p.query + 1])
        yield ids, chunk, order[s:s + batch_size]


def probe_logits(model, probes, edits=(), batch_size=32):
    """Logits (n_probes, vocab) at each probe's query, in the original order. `edits` is a list
    of edits, or a function edits(probes_of_the_batch) -> list (for per-probe edits).

    Example:
        base = probe_logits(model, probes)
        acc = (base.argmax(-1) == torch.tensor([p.answer for p in probes])).float().mean()
    """
    device = next(model.parameters()).device
    out = [None] * len(probes)
    for ids, chunk, idx in probe_batches(probes, batch_size):
        e = edits(chunk) if callable(edits) else edits
        logits = run(model, ids.to(device), edits=e)
        q = [p.query for p in chunk]
        for r, i in enumerate(idx):
            out[i] = logits[r, q[r]].float().cpu()
    return torch.stack(out) if out else torch.zeros(0)


def probe_accuracy(model, probes, edits=(), batch_size=32):
    """Fraction of probes whose top next token is the probe's answer.

    Example:
        probe_accuracy(model, probes, edits=[Zero("L1.attn.head0.output")])
    """
    logits = probe_logits(model, probes, edits, batch_size)
    return float((logits.argmax(-1) == torch.tensor([p.answer for p in probes])).float().mean())


# ---------------------------------------------------------------------------------------------
# Linear probes
# ---------------------------------------------------------------------------------------------
@dataclass
class LinearProbe:
    weight: torch.Tensor          # (n_classes, d) on standardised features
    bias: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor
    train_accuracy: float
    test_accuracy: float

    def predict(self, X):
        return (((X.float() - self.mean) / self.std) @ self.weight.T + self.bias).argmax(-1)


def fit_linear_probe(X, y, test_fraction=0.25, seed=0, l2=1e-3, steps=200):
    """Multinomial logistic regression on activations X (n, d) for labels y (n,), fitted in
    torch (L-BFGS, L2 penalty) on a seeded random train part and scored on the rest. Features
    are standardised with the train part's mean and std.

    Example:
        X = record(model, ids, ["L3.resid_post"])["L3.resid_post"][rows, pos]
        probe = fit_linear_probe(X, labels); probe.test_accuracy
    """
    X, y = X.float().cpu(), torch.as_tensor(y).long().cpu()
    n = len(y)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_test = int(round(n * test_fraction))
    test, train = perm[:n_test], perm[n_test:]
    mean, std = X[train].mean(0), X[train].std(0).clamp(min=1e-6)
    Z = (X - mean) / std
    k = int(y.max()) + 1
    W = torch.zeros(k, X.shape[1], requires_grad=True)
    b = torch.zeros(k, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Z[train] @ W.T + b, y[train]) + l2 * W.pow(2).sum()
        loss.backward()
        return loss
    with torch.enable_grad():
        opt.step(closure)
    W, b = W.detach(), b.detach()
    acc = lambda idx: float(((Z[idx] @ W.T + b).argmax(-1) == y[idx]).float().mean()) \
        if len(idx) else float("nan")
    return LinearProbe(W, b, mean, std, acc(train), acc(test))

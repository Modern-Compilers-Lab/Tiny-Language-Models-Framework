"""Edits: small classes that change one activation during a forward pass (design §4.5.2).

Every edit names a hook point (see codelab.models.hooks) and implements `new_value`, the
activation it wants instead. The base class `PositionEdit` then keeps the new value only at the
chosen token positions, so every edit accepts `positions=`:

    positions=None              every position (default)
    positions=[3, 7]            positions 3 and 7 of every row of the batch
    positions=[[3], [5, 6]]     one list per row of the batch
    positions=<bool tensor>     a (batch, tokens) mask

For a `.pattern` point the positions are QUERY positions (rows of the attention pattern).
Positions are absolute positions in the full sequence. In a KV-cached generation step
(hooks.generate) the activation holds only the new positions (context.offset on): an edit then
acts on those of its positions that are new, and positions not reached yet are skipped, so the
result equals rerunning the whole sequence at every step. Values given for the full sequence
(Patch, Replace, Resample sources, SetPattern tensors) are cut to the new positions the same way.

    from codelab.models import run
    from codelab.interp import Zero, Patch
    run(model, ids, edits=[Zero("L1.attn.head0.output", positions=[5])])
    run(model, ids, edits=[Patch.from_run(donor, ids, "L1.mlp.out")])      # paired-model exchange

Shipped: Zero, Mean, Resample, Patch, SetPattern, Add, Scale, KeepOnly (+ keep_only_heads), and
Capture, which changes nothing and keeps a small function of the activation (e.g. one row of an
attention pattern) when recording the full activation would not fit in memory.
"""
import torch

from ..models.hooks import Edit, head_counts, normalise, record, token_slice


def position_mask(positions, batch, tokens, device=None, offset=0):
    """A (batch, tokens) bool mask from any of the `positions=` forms (None -> all True), for
    the absolute positions offset .. offset + tokens - 1 (offset > 0: a KV-cached step).
    Positions past the end are not in this activation (not generated yet) and are skipped.

    Example:
        position_mask([1, 2], batch=2, tokens=4)        # rows 0 and 1, columns 1 and 2
        position_mask([[0], [3]], batch=2, tokens=4)
        position_mask([5, 9], batch=1, tokens=1, offset=9)    # tensor([[True]])
    """
    if positions is None:
        return torch.ones(batch, tokens, dtype=torch.bool, device=device)
    if torch.is_tensor(positions) and positions.dtype == torch.bool:
        full = positions.to(device)
        if offset or full.shape[-1] != tokens:
            full = full[..., offset:offset + tokens]
            if full.shape[-1] < tokens:                  # positions past the mask's end
                pad = torch.zeros(*full.shape[:-1], tokens - full.shape[-1], dtype=torch.bool,
                                  device=device)
                full = torch.cat((full, pad), dim=-1)
        return full.expand(batch, tokens)
    mask = torch.zeros(batch, tokens, dtype=torch.bool, device=device)

    def columns(cols):
        cols = [int(c) for c in cols]
        if offset:
            return [c - offset for c in cols if offset <= c < offset + tokens]
        return [c for c in cols if c < tokens]          # not reached yet (generation)

    positions = list(positions)
    if positions and isinstance(positions[0], (list, tuple, range)) or (
            positions and torch.is_tensor(positions[0]) and positions[0].dim() > 0):
        if len(positions) != batch:
            raise ValueError(f"{len(positions)} position lists for a batch of {batch}")
        for row, cols in enumerate(positions):
            mask[row, columns(cols)] = True
    else:
        mask[:, columns(positions)] = True
    return mask


def _mask_like(positions, activation, context):
    """position_mask for an activation (B, T, ...) at context.offset, shaped to broadcast."""
    mask = position_mask(positions, activation.shape[0], activation.shape[1], activation.device,
                         context.offset if context is not None else 0)
    return mask.view(mask.shape + (1,) * (activation.dim() - 2))


class PositionEdit(Edit):
    """Base class of the interp edits: subclasses implement new_value(activation, context);
    the result is used only at `positions` (dimension 1 of the activation, the token axis)."""

    def __init__(self, point, positions=None):
        super().__init__(point)
        self.positions = positions

    def new_value(self, activation, context):
        raise NotImplementedError

    def apply(self, activation, context):
        new = self.new_value(activation, context)
        if self.positions is None:
            return new
        return torch.where(_mask_like(self.positions, activation, context), new, activation)


class Zero(PositionEdit):
    """Set the activation to zero (zero ablation).

    Example:
        run(model, ids, edits=[Zero("L3.attn.head2.output")])
        run(model, ids, edits=[Zero("L3.mlp.out", positions=[10])])
    """

    def new_value(self, activation, context):
        return torch.zeros_like(activation)


class Scale(PositionEdit):
    """Multiply the activation by `factor` (0 ablates, 2 boosts; tiny_scale/repro/interp.py
    termination_acc `copy_x{k}` scales head outputs this way).

    Example:
        run(model, ids, edits=[Scale("L3.attn.head2.output", 4.0)])
    """

    def __init__(self, point, factor, positions=None):
        super().__init__(point, positions)
        self.factor = factor

    def new_value(self, activation, context):
        return activation * self.factor


class Add(PositionEdit):
    """Add a vector (steering): activation + scale * vector, broadcast over batch and tokens.

    Example:
        direction = acts_a["L4.resid_post"].mean((0, 1)) - acts_b["L4.resid_post"].mean((0, 1))
        run(model, ids, edits=[Add("L4.resid_post", direction, scale=2.0)])
    """

    def __init__(self, point, vector, scale=1.0, positions=None):
        super().__init__(point, positions)
        self.vector, self.scale = vector, scale

    def new_value(self, activation, context):
        return activation + self.scale * self.vector.to(activation.device, activation.dtype)


class Patch(PositionEdit):
    """Replace the activation by the value it had in another run: the same model on another
    input (activation patching) or ANOTHER MODEL of the same architecture on the same or another
    input (paired-model exchange, tiny_scale/repro/crossmed.py). `value` has the activation's
    shape (or broadcasts to it); build it with `Patch.from_run` or `patches_from_run`.

    Example:
        donor = record(clean_model, ids, ["L2.attn.head1.output"])["L2.attn.head1.output"]
        run(model, ids, edits=[Patch("L2.attn.head1.output", donor)])
        run(model, ids, edits=[Patch.from_run(clean_model, ids, "L2.attn.head1.output")])
    """

    def __init__(self, point, value, positions=None):
        super().__init__(point, positions)
        self.value = value

    def new_value(self, activation, context):
        value = token_slice(self.value, activation, context).to(activation.device,
                                                                activation.dtype)
        if value.shape != activation.shape:
            value = value.expand_as(activation)
        return value.clone()

    @classmethod
    def from_run(cls, model, inputs, point, positions=None):
        """Record `point` in `model` on `inputs` and return a Patch with that value."""
        return cls(point, record(model, inputs, [point])[point], positions)


def patches_from_run(model, inputs, points, positions=None):
    """One Patch per point, all recorded in a single forward pass of `model` on `inputs`.

    Example:
        edits = patches_from_run(donor, ids, ["L1.attn.head0.value", "L1.attn.head3.value"])
        logits = run(recipient, ids, edits=edits)
    """
    acts = record(model, inputs, list(points))
    return [Patch(p, acts[p], positions) for p in points]


class Mean(PositionEdit):
    """Replace the activation by its mean over a reference set (mean ablation). The mean is over
    every real token (attention_mask == 1) of every reference batch, as the StarCoder engine's
    mean ablation (codelab/experiments/starcoder_paper_experiments/ablation_engine.py
    Engine.ranking_means / hook mode 'mean'). Give `value` directly, or `model` and `reference`
    (input_ids, a dict with attention_mask, or a list of either).

    Example:
        edit = Mean("L5.attn.head3.output", model=model, reference=[batch_a1, batch_a2])
        run(model, ids, edits=[edit])
    """

    def __init__(self, point, value=None, model=None, reference=None, positions=None):
        super().__init__(point, positions)
        self.value = value if value is not None else mean_activation(model, reference, point)

    def new_value(self, activation, context):
        return self.value.to(activation.device, activation.dtype).expand_as(activation).clone()


def mean_activation(model, reference, point):
    """Mean of `point` over all real tokens of the reference batches (a vector).

    Example:
        mu = mean_activation(model, [ids_a, ids_b], "L2.mlp.out")     # (d_model,)
    """
    batches = reference if isinstance(reference, (list, tuple)) else [reference]
    total, count = 0.0, 0
    for inputs in batches:
        x = record(model, inputs, [point])[point].double()
        if isinstance(inputs, dict) and inputs.get("attention_mask") is not None:
            mask = inputs["attention_mask"].to(x.device).bool()
        else:
            mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        total = total + x[mask].sum(0)
        count += int(mask.sum())
    return (total / count).float()


class Resample(PositionEdit):
    """Take the activation from a run on ANOTHER input of the same model (resample ablation),
    with tokens aligned by `position_map`: map[t] = source position for target position t, or -1
    to keep the original value at t. Without a map, positions are aligned one to one (the source
    must then be at least as long). `positions.position_map` builds a map between a record and
    its renamed copy.

    Example:
        src = record(model, other_ids, ["L1.resid_post"])["L1.resid_post"]
        run(model, ids, edits=[Resample("L1.resid_post", src, position_map=[0, 1, 2, -1])])
    """

    def __init__(self, point, source, position_map=None, positions=None):
        super().__init__(point, positions)
        self.source, self.position_map = source, position_map

    def new_value(self, activation, context):
        src = self.source.to(activation.device, activation.dtype)
        B, T = activation.shape[:2]
        o = context.offset if context is not None else 0
        if self.position_map is None:
            index = torch.arange(o, o + T, device=activation.device).expand(B, T)
        else:
            index = torch.as_tensor(self.position_map, device=activation.device).long()
            index = index[..., o:o + T]
            index = index.expand(B, T) if index.dim() == 1 else index
        keep = index < 0
        gather = index.clamp(min=0).view(B, T, *([1] * (activation.dim() - 2)))
        new = torch.gather(src.expand(B, *src.shape[1:]), 1,
                           gather.expand(B, T, *activation.shape[2:]))
        keep = keep.view(B, T, *([1] * (activation.dim() - 2)))
        return torch.where(keep, activation, new)

    @classmethod
    def from_run(cls, model, inputs, point, position_map=None, positions=None):
        """Record `point` on `inputs` and resample from it."""
        return cls(point, record(model, inputs, [point])[point], position_map, positions)


class SetPattern(PositionEdit):
    """Force where a head looks: change its attention pattern at the query `positions` and let
    the head's output be recomputed from it (hooks computes output = pattern @ value AFTER the
    pattern edit, so the change reaches the residual stream).

    `keys` says where to look: a list of key positions (same for every row), one list per row, or
    a tensor with the full new row(s) (batch, keys) / pattern (batch, queries, keys). A list puts
    equal weight on its positions. The new row is
        (1 - weight) * own row + weight * target row
    which sums to one; weight=1 replaces the row, as Aziz's force_heads.py `forced_logits`
    (release_2026/dry_framework_new/05_xai) and the StarCoder engine's Engine.force do. Rows
    with an empty key list are left unchanged.

    Example:
        # head L3.H5 at query 20 looks only at positions 4 and 11
        run(model, ids, edits=[SetPattern("L3.attn.head5.pattern", keys=[4, 11], positions=[20])])
    """

    def __init__(self, point, keys, weight=1.0, positions=None):
        super().__init__(point, positions)
        if not normalise(point).endswith(".pattern"):
            raise ValueError("SetPattern edits a .pattern point")
        self.keys, self.weight = keys, weight

    def target(self, activation, offset=0):
        """The forced pattern (batch, queries, keys) and a (batch,) mask of rows to change
        (queries are positions offset.., keys all positions 0..)."""
        B, Tq, Tk = activation.shape
        if torch.is_tensor(self.keys):
            t = self.keys.to(activation.device, activation.dtype)
            if t.dim() == 3 and t.shape[1] > 1 and offset:       # full pattern: the new rows
                t = t[:, offset:offset + Tq]
            t = t[..., :Tk]
            t = t.unsqueeze(1).expand(B, Tq, Tk) if t.dim() == 2 else t.expand(B, Tq, Tk)
            return t, torch.ones(B, dtype=torch.bool, device=activation.device)
        keys = list(self.keys)
        per_row = keys and isinstance(keys[0], (list, tuple, range))
        rows = keys if per_row else [keys] * B
        if per_row and len(rows) != B:
            raise ValueError(f"{len(rows)} key lists for a batch of {B}")
        t = torch.zeros(B, Tk, dtype=activation.dtype, device=activation.device)
        has = torch.zeros(B, dtype=torch.bool, device=activation.device)
        for b, cols in enumerate(rows):
            if len(cols):
                t[b, [int(c) for c in cols]] = 1.0 / len(cols)
                has[b] = True
        return t.unsqueeze(1).expand(B, Tq, Tk), has

    def new_value(self, activation, context):
        target, has = self.target(activation, context.offset if context is not None else 0)
        new = (1 - self.weight) * activation + self.weight * target
        return torch.where(has.view(-1, 1, 1), new, activation)


class KeepOnly(PositionEdit):
    """Zero the activation everywhere EXCEPT at `positions` (the complement of Zero). To keep
    only some heads, use `keep_only_heads`.

    Example:
        run(model, ids, edits=[KeepOnly("L2.attn.head0.output", positions=[7, 8])])
    """

    def new_value(self, activation, context):
        return activation

    def apply(self, activation, context):
        mask = _mask_like(self.positions, activation, context)
        return torch.where(mask, activation, torch.zeros_like(activation))


def keep_only_heads(model, heads, part="output", positions=None):
    """Edits that zero every attention head except `heads` [(layer, head), ...]; with positions,
    the kept heads are also zeroed outside those positions.

    Example:
        edits = keep_only_heads(model, [(3, 1), (5, 0)])
        run(model, ids, edits=edits)
    """
    n_layers, n_heads = head_counts(model)
    keep = {tuple(h) for h in heads}
    edits = []
    for l in range(n_layers):
        for h in range(n_heads):
            point = f"L{l}.attn.head{h}.{part}"
            if (l, h) not in keep:
                edits.append(Zero(point))
            elif positions is not None:
                edits.append(KeepOnly(point, positions))
    return edits


def head_edits(edit_class, heads, part="output", **kwargs):
    """One edit of `edit_class` per head: head_edits(Zero, [(0, 1), (2, 3)]).

    Example:
        run(model, ids, edits=head_edits(Scale, [(1, 2)], factor=0.0))
    """
    return [edit_class(f"L{l}.attn.head{h}.{part}", **kwargs) for l, h in heads]


class Capture(Edit):
    """Change nothing; keep fn(activation) in `.values` (one entry per forward pass). Use it to
    read a few numbers from a big activation, e.g. one query row of every head's pattern.

    Example:
        cap = Capture("L2.attn.head1.pattern", lambda p: p[:, -1, :])   # last query row
        run(model, ids, edits=[cap]); cap.values[0].shape               # (batch, tokens)
    """

    def __init__(self, point, fn=lambda a: a):
        super().__init__(point)
        self.fn, self.values = fn, []

    def apply(self, activation, context):
        self.values.append(self.fn(activation).detach())
        return activation

"""interp: looking inside a model (design §4.5).

Three operations on the hook points of codelab.models.hooks:

    acts = interp.record(model, ids, ["L1.attn.head0.pattern", "L1.resid_post"])   # 1. record
    logits = interp.run(model, ids, edits=[interp.Zero("L1.attn.head0.output")])   # 2. edit
    dla = interp.logit_attribution(model, ids, [5], correct=[eq_id])               # 3. read out

Files: edits.py (Zero, Mean, Resample, Patch, SetPattern, Add, Scale, KeepOnly, Capture),
positions.py (spans -> tokens, paired views, probes, A/B splits), readouts.py (logits, logit
lens, logit attribution, attention to spans, linear probes), methods/ (copy score, ablation
curves, forced attention, patching, attribution tables, trace interventions; one file each).
Generation with edits and a KV cache: codelab.models.hooks.generate / Decoder.
"""
from ..models.hooks import Edit, Replace, points, record, run
from .edits import (Add, Capture, KeepOnly, Mean, Patch, PositionEdit, Resample, Scale, SetPattern,
                    Zero, head_edits, keep_only_heads, mean_activation, patches_from_run,
                    position_mask)
from .positions import (Pair, Probe, TokenSpan, Tokenized, boundary_probes, char_to_tokens,
                        encode_with_offsets, name_start_probes, pair, position_map, positions,
                        split_by_group, token_spans, tokenize)
from .readouts import (LinearProbe, all_heads, attention_to, fit_linear_probe, head_counts,
                       logit_attribution, logit_diff, logit_lens, logits_at, probe_accuracy,
                       probe_batches, probe_logits)
from . import readouts as readout
from . import methods

__all__ = ["Add", "Capture", "Edit", "KeepOnly", "LinearProbe", "Mean", "Pair", "Patch",
           "PositionEdit", "Probe", "Replace", "Resample", "Scale", "SetPattern", "TokenSpan",
           "Tokenized", "Zero", "all_heads", "attention_to", "boundary_probes", "char_to_tokens",
           "encode_with_offsets", "fit_linear_probe", "head_counts", "head_edits",
           "keep_only_heads", "logit_attribution", "logit_diff", "logit_lens", "logits_at",
           "mean_activation", "methods", "name_start_probes", "pair", "patches_from_run",
           "points", "position_map", "position_mask", "positions", "probe_accuracy",
           "probe_batches", "probe_logits", "readout", "record", "run", "split_by_group",
           "token_spans", "tokenize"]

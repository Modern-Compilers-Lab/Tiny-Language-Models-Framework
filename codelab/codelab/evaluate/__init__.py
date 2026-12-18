"""Evaluate: tasks that score a model on a dataset (design §4.4).

A task is a function task(model, ..., dataset) -> Scores; Scores keeps one row per item
(`per_item`, a pandas DataFrame) and aggregate metrics (`accuracy`, `correct`, `n`, `metrics`).

    from codelab import evaluate
    s = evaluate.trace_exact_match(model, test)                       # TinyPy
    s = evaluate.idrep(model, tok, functions)                         # real code
    s = evaluate.humaneval(model, tok, "HumanEval.jsonl")             # benchmarks
    s = evaluate.trace_exact_match(model, test, edits=[Scale("L1.attn.head0.output", 0)])
    results.add("accuracy.csv", **s.summary()); results.save("per_item.csv", s.per_item)

Files: kinds.py (the three kinds: generate_and_check, predict_at_positions, rank_candidates,
and Scores / retention), tinypy_tasks.py, code_tasks.py, benchmarks.py.
"""
from .benchmarks import (humaneval, load_benchmark, mbpp, pass_at_1, r3b_rows, rename_prompt,
                         run_program, truncate_completion)
from .code_tasks import (cloze, cloze_candidates, idrep, misuse_detection, misuse_localization,
                         nonidentifier, records_from_cloze_items, records_from_curve_views,
                         records_from_misuse_items, records_from_views, records_from_vmloc_items)
from .kinds import (Candidate, Scores, encode, generate_and_check, greedy_generate,
                    predict_at_positions, rank_candidates, retention, span_tokens)
from .tinypy_tasks import (CLASSES, first_divergence, name_endings, token_classes,
                           trace_exact_match)

__all__ = ["CLASSES", "Candidate", "Scores", "cloze", "cloze_candidates", "encode",
           "first_divergence", "generate_and_check", "greedy_generate", "humaneval", "idrep",
           "load_benchmark", "mbpp", "misuse_detection", "misuse_localization", "name_endings",
           "nonidentifier", "pass_at_1", "predict_at_positions", "r3b_rows", "rank_candidates",
           "records_from_cloze_items", "records_from_curve_views", "records_from_misuse_items",
           "records_from_views", "records_from_vmloc_items", "rename_prompt", "retention",
           "run_program", "span_tokens", "token_classes", "trace_exact_match",
           "truncate_completion"]

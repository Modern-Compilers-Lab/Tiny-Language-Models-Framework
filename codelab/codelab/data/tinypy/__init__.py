"""TinyPy: small generated Python programs with their execution traces.

Native generator (three stages: structure -> execution -> names; see generator.py):

    from codelab.data import tinypy
    programs = tinypy.generate("alpha", n=10_000, seed=454647)          # Dataset of Records
    named = tinypy.generate("alpha", n=10_000, seed=454647, names=policy)
    train, test = tinypy.split_by_skeleton(named, [0.9, 0.1])
    texts = tinypy.to_texts(train, "trace")                              # or "code", "output"

Historical generators, byte-identical to the original scripts (see legacy.py):

    ds = tinypy.legacy.generate_rq(24_000_000, rarity=0.1)               # Ibrahim, TinyLM sweep
    ds = tinypy.legacy.generate_skeleton(1024, seed=909091, pct=10)      # Aziz, ICLR paper

Every record: code = the program, target = its trace, spans = variable occurrences (kind
"variable", name, id = variable number by first appearance, occurrence) in code and target, plus
"trace_step" spans in the target. `measured_diversity(ds)` gives the share of the name space used
per name length.

Files: grammar.py (specs, skeletons), generator.py (execution, names, generate), text.py
(parsing, formats, diversity), legacy.py (the original scripts).
"""
from . import legacy
from .generator import (CanonicalNames, ProgramError, canonical_name, choose_names, fill_names,
                        generate, generate_programs, program_stats, split_by_skeleton,
                        trace_program, trace_skeleton)
from .grammar import (ALPHA, BETA, LANGUAGES, GrammarSpec, keep_structure, language, render,
                      sample_skeleton)
from .text import (FORMATS, final_state, make_record, measured_diversity, parse_trace,
                   read_trace_file, to_text, to_texts, variable_names)

__all__ = ["ALPHA", "BETA", "FORMATS", "LANGUAGES", "CanonicalNames", "GrammarSpec",
           "ProgramError", "canonical_name", "choose_names", "fill_names", "final_state",
           "generate", "generate_programs", "keep_structure", "language", "legacy",
           "make_record", "measured_diversity", "parse_trace", "program_stats", "read_trace_file",
           "render", "sample_skeleton", "split_by_skeleton", "to_text", "to_texts",
           "trace_program", "trace_skeleton", "variable_names"]

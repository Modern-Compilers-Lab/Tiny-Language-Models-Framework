# Original code

The scripts that produced published or earlier results. TinyLM runs them **without changing them**, through
`tinylm.legacy.run`, so that a result can be obtained again exactly as it was first obtained. New experiments use the
library (`tinylm/tinylm/`) instead.

| Folder | What it is | Used by |
|---|---|---|
| `dry_framework_new/` | Tracing-model experiments of the paper on variable renaming: data, training, evaluation, analyses | `questions/renaming/` |
| `other_models/` | Zakaria's code for small models of real code: corpora, training, seven benchmarks, renaming experiments. Its guides are in [`other_models/docs/`](other_models/docs/README.md) | `questions/names/` |
| `research_question_1/` | Generators and trainers of the tests on program structure (nesting, length, positional encodings) | `questions/tracing/` |
| `research_question_2/` | Generators, trainer and evaluation of the tests on variable renaming | `questions/renaming/`, `questions/tracing/` |

`other_models/`, `research_question_1/` and `research_question_2/` are copies of the folders with the same names in
`archive/release_2026/`, so that TinyLM does not depend on anything outside `tinylm/`. Only the files that TinyLM runs are copied
for the two research questions. Paths were edited where a script named its own location. The packages that all this code needs
are installed with TinyLM: `pip install -e "tinylm[all]"`.

If you correct an error here, say so in the README of every question that uses the file: its results may change.

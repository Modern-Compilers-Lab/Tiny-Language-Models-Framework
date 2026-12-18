"""Functions of several programming languages, for the adaptation and for its evaluation.

  export   one <language>.jsonl per language from the CodeSearchNet parquet files
           (code-search-net/code_search_net on the Hugging Face hub), one function per line;
  build    one training file from the exported functions of several languages, in one of the
           arms: plain (as they are), handles (a share of the local variables replaced by
           reference tokens with a declared spelling, languages.handle_code), random (the
           same share given random names, the comparison), bare (a share of the local
           variables replaced by reference tokens with no declared spelling,
           languages.bare_code), mixed (one function in two as in handles, the other as in
           random) or matched (one function in two with random names for every local
           variable, the other with a bare reference token for every local variable: the two
           ways the wrapper presents unfamiliar code) or matched3 (the same with a third
           treatment in turn: every local variable behind a reference token declared with its
           spelling, a quarter of the spellings random, as the declared reading presents it).

The functions of the arms are the same, in the same order, so that two adaptations differ by
the treatment of the names alone.
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import languages as L  # noqa: E402

ARMS = ("plain", "handles", "random", "bare", "mixed", "matched", "matched3")
# Arms that alternate between two treatments, function by function: (treatment, share of the
# variables, or None for the share given with --mix).
ALTERNATING = dict(
    mixed=(("handles", None), ("random", None)),
    matched=(("random", 1.0), ("bare", 1.0)),
    matched3=(("random", 1.0), ("bare", 1.0), ("handles", 1.0)),
)
REPOSITORY = "code-search-net/code_search_net"


def export(languages, split, out, limit, seed=0):
    """Write <out>/<language>.jsonl, the functions of one split in a fixed random order."""
    import pyarrow.parquet as pq
    from huggingface_hub import list_repo_files, hf_hub_download

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = list_repo_files(REPOSITORY, repo_type="dataset")
    report = {}
    for language in languages:
        parts = sorted(f for f in files if f.startswith("%s/%s-" % (language, split)))
        if not parts:
            raise ValueError("No %s files for %s" % (split, language))
        codes = []
        for part in parts:
            table = pq.read_table(
                hf_hub_download(REPOSITORY, part, repo_type="dataset"), columns=["func_code_string"],
                use_threads=False,
            )
            codes += table.column("func_code_string").to_pylist()
        random.Random(seed).shuffle(codes)
        codes = codes[:limit] if limit else codes
        with open(out / (language + ".jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for code in codes:
                f.write(json.dumps(dict(code=code, language=language), ensure_ascii=False) + "\n")
        report[language] = len(codes)
    return report


def treat(code, language, arm, mix, seed):
    if arm == "plain":
        return code, 0
    if arm == "handles":
        return L.handle_code(code, language, mix, seed)
    if arm == "random":
        return L.random_code(code, language, mix, seed)
    if arm == "bare":
        return L.bare_code(code, language, mix, seed)
    raise ValueError("Unknown arm %r; choose from %s" % (arm, ", ".join(ARMS)))


def build(source, languages, arm, out, per_language, mix=0.5, seed=2):
    """One JSONL of treated functions, the languages mixed in a fixed random order."""
    rows = []
    for language in languages:
        with open(Path(source) / (language + ".jsonl"), encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= per_language:
                    break
                rows.append((language, json.loads(line)["code"]))
    random.Random(seed).shuffle(rows)
    stats = Counter()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for index, (language, code) in enumerate(rows):
            one, share = (arm, None) if arm not in ALTERNATING else ALTERNATING[arm][index % len(ALTERNATING[arm])]
            new, n = treat(code, language, one, mix if share is None else share, seed)
            stats["rows"] += 1
            stats["rows_" + language] += 1
            stats["changed"] += new != code
            stats["variables_replaced"] += n
            f.write(json.dumps(dict(code=new, language=language), ensure_ascii=False) + "\n")
    report = dict(stats, arm=arm, mix=mix, seed=seed, languages=list(languages))
    Path(str(out) + ".manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("--languages", default=",".join(L.LANGUAGES))
    e.add_argument("--split", default="test", choices=["train", "validation", "test"])
    e.add_argument("--out", required=True)
    e.add_argument("--limit", type=int, default=0, help="functions per language (0: all)")
    b = sub.add_parser("build")
    b.add_argument("--input", required=True, help="folder of the exported functions")
    b.add_argument("--languages", required=True)
    b.add_argument("--arm", choices=ARMS, required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--per-language", type=int, default=60000)
    b.add_argument("--mix", type=float, default=0.5)
    b.add_argument("--seed", type=int, default=2)
    a = p.parse_args(argv)
    if a.command == "export":
        report = export(a.languages.split(","), a.split, a.out, a.limit)
    else:
        report = build(a.input, a.languages.split(","), a.arm, a.out, a.per_language, a.mix, a.seed)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

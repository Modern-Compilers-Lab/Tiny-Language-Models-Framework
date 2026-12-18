"""Apply the rule on merged prefixes (crosslang.prepare) to results measured before it.

crosslang.py once measured every use of a variable whose name starts a token, including
names whose first token carries a tab ("\\tcount"). A reference token after a tab follows a
tab alone, which tells the model that a reference token comes. This script replays the choice
of functions and items of a finished run with the tokenizer of its model, checks that it finds
exactly the items that were measured, and writes the same results without the items after a
merged prefix: summaries computed again from the per-item marks, and the per-item file. Only
the tokenizer is loaded, not the model.

    python crossfilter.py --run RUN/crosslang --model MODEL --data-dir DATA/test --out RUN/crosslang-clean
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crosslang as X  # noqa: E402

KEYS = ("right", "whole", "among")


def replay(tok, data_dir, language, report, limit, lines):
    """For each measured item, whether it is kept by the rule, and the same for the lines; with
    the functions and candidates of the replay, to compare with what was recorded. (Runs that
    did not record the length limits of a function used the defaults, 150 and 6,000.)"""
    min_chars, max_chars = report.get("min_chars", 150), report.get("max_chars", 6000)
    pieces = X.Pieces(tok)
    rng = random.Random(report["seed"])
    keep, owners, candidates, line_keep, line_owners = [], [], [], [], []
    read = functions = differ = 0
    with open(Path(data_dir) / (language + ".jsonl"), encoding="utf-8") as f:
        for line in f:
            if functions >= limit:
                break
            code = json.loads(line)["code"]
            if not min_chars <= len(code) <= max_chars:
                continue
            read += 1
            texts = X.view_texts(code, language, report["views"], report["seed"])
            if texts is None:
                continue
            ready = X.prepare(tok, pieces, texts, report["max_len"], report["bos"], keep_merged=True)
            if isinstance(ready, str):
                continue
            _, items, _, _ = ready
            if not items:
                continue
            functions += 1
            keep += [not item["merged"] for item in items]
            # A kept item must start the name with the same white space in every view.
            differ += sum(len({p["lead"] for p in item["views"].values()}) > 1 for item in items if not item["merged"])
            owners += [read] * len(items)
            candidates += [item["n"] for item in items]
            if len(line_keep) < lines:
                line_keep.append(not rng.choice(items)["merged"])
                line_owners.append(read)
    return dict(keep=keep, owners=owners, candidates=candidates, line_keep=line_keep, line_owners=line_owners,
                differ=differ)


def pick(marks, keep):
    return "".join(m for m, k in zip(marks, keep) if k)


def summary_of(per_item, views):
    out = {}
    base = per_item["views"]["original"]["right"] if "original" in views else None
    for view in views:
        marks = per_item["views"][view]
        n = len(marks["right"])
        right = marks["right"]
        kept = [r for r, b in zip(right, base) if b == "1"] if base else []
        written = per_item.get("lines", {}).get(view)
        out[view] = dict(
            n=n,
            accuracy=right.count("1") / n,
            whole=marks["whole"].count("1") / n,
            among=marks["among"].count("1") / n,
            retention=kept.count("1") / len(kept) if kept else None,
            line=written.count("1") / len(written) if written else None,
            n_lines=len(written) if written else 0,
        )
    return out


def refilter(run, model, data_dir, out):
    from transformers import AutoTokenizer

    report = json.loads((Path(run) / "crosslang.json").read_text())
    per_items = json.loads((Path(run) / "crosslang_items.json").read_text())
    tok = AutoTokenizer.from_pretrained(model)
    views = report["views"]
    new_report = dict(report, languages={}, refiltered_from=str(run))
    new_items = {}
    for language, block in report["languages"].items():
        per = per_items[language]
        lines = block["summary"][views[0]].get("n_lines", 0)
        r = replay(tok, data_dir, language, report, block["counts"]["functions"], lines)
        # The replay must find exactly the items that were measured.
        if r["owners"] != per["function"] or r["candidates"] != per["candidates"]:
            raise ValueError("%s: the replay does not find the measured items" % language)
        if lines and r["line_owners"] != per.get("line_function"):
            raise ValueError("%s: the replay does not find the measured lines" % language)
        keep, line_keep = r["keep"], r["line_keep"]
        clean = dict(
            function=[o for o, k in zip(per["function"], keep) if k],
            candidates=[c for c, k in zip(per["candidates"], keep) if k],
            views={view: {key: pick(per["views"][view][key], keep) for key in KEYS} for view in views},
            line_function=[o for o, k in zip(per.get("line_function", []), line_keep) if k],
            lines={view: pick(marks, line_keep) for view, marks in per.get("lines", {}).items()},
        )
        new_items[language] = clean
        n = len(clean["candidates"])
        counts = dict(block["counts"], items_after_a_merged_prefix=len(keep) - n,
                      lines_after_a_merged_prefix=len(line_keep) - sum(line_keep),
                      kept_items_with_different_leads=r["differ"])
        new_report["languages"][language] = dict(
            counts=counts,
            n_items=n,
            chance=sum(1 / c for c in clean["candidates"]) / n,
            mean_candidates=sum(clean["candidates"]) / n,
            summary=summary_of(clean, views),
        )
        print("%-10s %d of %d items kept, %d of %d lines; kept items with different leads: %d"
              % (language, n, len(keep), sum(line_keep), len(line_keep), r["differ"]), flush=True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "crosslang.json").write_text(json.dumps(new_report, indent=2) + "\n", encoding="utf-8")
    (out / "crosslang_items.json").write_text(json.dumps(new_items) + "\n", encoding="utf-8")
    return new_report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", required=True, help="folder with crosslang.json and crosslang_items.json")
    p.add_argument("--model", required=True, help="the model folder (only its tokenizer is read)")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    refilter(a.run, a.model, a.data_dir, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

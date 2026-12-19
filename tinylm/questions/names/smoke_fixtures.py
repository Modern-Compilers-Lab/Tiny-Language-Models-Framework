"""Build the tiny local fixtures that `--smoke` runs of the names/ and realcode/ questions read.

    python questions/names/smoke_fixtures.py OUT [--checkpoint DIR]

Writes OUT/profile.json (set TINYLM_PROFILE to it) and, under OUT:

    tokenizer/                 the tiny_starcoder_py tokenizer (copied from --checkpoint, or downloaded)
    eval_corpus/               40 CodeSearchNet functions (Zakaria's fixture) + 10 / 30 ClozeTest items
    other_models_work/              the layout of Zakaria's om_runs folder (hpc/common.sh), tiny:
        datasets/codeparrot/data/codeparrot.jsonl         200 rows built from the 40 functions
        datasets/multilang/{train,test}/<language>.jsonl  their test fixtures, 4 languages
        datasets/bench-src/<benchmark>/{train,dev,test}.jsonl   a few rows per benchmark
        models/<name>/model    random 2-layer models (width 64, 4 heads, real tokenizer),
                               one per family, linked under every model name of runner.MODELS
        experiments/starcoder-codeparrot-lr3e-4/{corpus,lexicon}

Nothing is downloaded, except the public tokenizer when --checkpoint does not exist. Zakaria's code is imported read-only (lexicon.build, test CASES).
The 19M StarCoder checkpoints themselves are not copied: smoke runs of realcode/ read the
stored ones (profile path starcoder19m_runs) on a few functions.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]                       # the tlmf clone
ORIGINAL = REPO / "tinylm/originals/other_models"
EXPERIMENT = ORIGINAL / "experiments/robustness_to_variable_renaming"
ROOT = REPO.parent                           # the parent folder of the clone
DEFAULT_CHECKPOINT = ROOT / "codelab/experiments/small_scale_diversity_starcoder/runs/starcoder/plain-s1337/snap100"

sys.path.insert(0, str(HERE))
import runner  # noqa: E402  (model registry)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def tiny_models(tokenizer_dir, out):
    import torch
    from transformers import (AutoModelForCausalLM, AutoTokenizer, GPTBigCodeConfig,
                              GPTNeoXConfig, LlamaConfig)
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    n = len(tok)
    configs = {
        "gpt_bigcode": GPTBigCodeConfig(vocab_size=n, n_embd=64, n_head=4, n_layer=2, n_positions=2048,
                                        attn_pdrop=0, resid_pdrop=0, embd_pdrop=0, multi_query=True,
                                        bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id),
        "llama": LlamaConfig(vocab_size=n, hidden_size=64, num_attention_heads=4, num_key_value_heads=2,
                             num_hidden_layers=2, intermediate_size=96, max_position_embeddings=2048,
                             bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id),
        "gpt_neox": GPTNeoXConfig(vocab_size=n, hidden_size=64, num_attention_heads=4, num_hidden_layers=2,
                                  intermediate_size=96, max_position_embeddings=2048, rotary_pct=0.25,
                                  attention_dropout=0, hidden_dropout=0,
                                  bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id),
    }
    paths = {}
    for arch, cfg in configs.items():
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(cfg).eval()
        folder = out / f"_tiny_{arch}" / "model"
        model.save_pretrained(folder)
        tok.save_pretrained(folder)
        paths[arch] = folder.parent
    return paths


def cloze_from_functions(recs, n):
    """Items of the same shape as the paper's cache: hide the last call or attribute name of a function; view k
    gives unseen names to its first k arguments and assigned variables."""
    import ast
    import io
    import keyword
    import random
    import tokenize
    rng, items = random.Random(0), []
    layout = (tokenize.NEWLINE, tokenize.NL, tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT, tokenize.ENDMARKER)
    for i, rec in enumerate(recs):
        tokens = [t.string for t in tokenize.generate_tokens(io.StringIO(rec["src"]).readline) if t.type not in layout]
        tree = ast.parse(rec["src"])
        names = ([a.arg for a in ast.walk(tree) if isinstance(a, ast.arg)]
                 + [a.id for a in ast.walk(tree) if isinstance(a, ast.Name) and isinstance(a.ctx, ast.Store)])
        local = list(dict.fromkeys(names))
        places = [j for j, t in enumerate(tokens) if j > 3 and t.isidentifier() and not keyword.iskeyword(t)
                  and t not in local and tokens[j - 1] != "def"]
        if not places or not local:
            continue
        new = {v: "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=max(4, len(v)))) for v in local}
        views = {str(k): [new[t] if t in local[:k] else t for t in tokens] for k in (0, 1, 2, 4, 8)}
        items.append(dict(id=i, mask=places[-1], gold=tokens[places[-1]], safe=True, views=views))
        if len(items) == n:
            break
    golds = [it["gold"] for it in items]
    top = max(sorted(set(golds)), key=golds.count)
    meta = dict(source="smoke fixture made from the repository's functions", n_items=n, n_safe=n, frac_safe=1.0,
                majority_answer=[top, golds.count(top)])
    return dict(n_sample=n, seed=564, items=items, meta=meta)      # 564: the seed their scripts expect


def cloze_fixture(eval_corpus_archive, out, n=30):
    """30 ClozeTest items, as cloze_all_items_n30.json and as benchmark rows. They come from the paper's
    cache when it is on this machine, else from the functions of the repository."""
    import subprocess
    if Path(eval_corpus_archive).exists():
        raw = subprocess.run(["tar", "-I", "zstd", "-xOf", str(eval_corpus_archive),
                              "eval_corpus/cloze_all_items_n3000.json"], capture_output=True, check=True).stdout
        doc = json.loads(raw)
    else:
        doc = cloze_from_functions(json.loads((out / "real6_corpus.json").read_text())["recs"], n)
    items = doc["items"][:n]
    for size, name in ((10, 10), (n, n), (n, 3000)):      # n3000: the name their scripts ask for, 30 items
        (out / f"cloze_all_items_n{name}.json").write_text(json.dumps(dict(doc, n_sample=name, items=items[:size])))
    choices = sorted({it["gold"] for it in doc["items"]})
    rows = []
    for it in items:
        tokens = list(it["views"]["0"])
        mask = it["mask"]
        tokens[mask] = "<mask>"
        rows.append(dict(id=str(it["id"]), split="test", prefix=" ".join(tokens[:mask]),
                         suffix=" ".join(tokens[mask + 1:]), gold=it["gold"], choices=choices,
                         pl_tokens=tokens, mask_index=mask))
    return rows


def bench_sources(out, cloze_rows):
    """A few normalized rows per benchmark, in the shape of their tests (benchmark prepare --source)."""
    py = dict(train=[["def", "f", "(", "x", ")", ":", "return", "x"]] * 3,
              dev=[["x", "=", "1"]], test=[["def", "g", "(", "y", ")", ":", "return", "y", "+", "1"]] * 3)
    for split, codes in py.items():
        write_jsonl(out / "codexglue_py150" / f"{split}.jsonl",
                    [dict(id=f"{split}{i}", split=split, code=c) for i, c in enumerate(codes)])
    write_jsonl(out / "codexglue_cloze_all" / "test.jsonl", cloze_rows)
    write_jsonl(out / "codexglue_cloze_maxmin" / "test.jsonl",
                [dict(id=f"m{i}", split="test", prefix="return max ( a , b ) if x else ",
                      gold=g, choices=["max", "min"]) for i, g in enumerate(["max", "min", "min"])])
    for split in ("train", "dev", "test"):
        rows = []
        for i in range(3):
            row = dict(id=f"{split}{i}", split=split, buggy_tokens="x = ( 1 <NEWLINE>")
            if split == "test":
                row.update(chunk=3, error_type="unbalanced (){}[]")
            else:
                row.update(fixed_tokens="x = ( 1 ) <NEWLINE>")
            rows.append(row)
        write_jsonl(out / "bifi" / f"{split}.jsonl", rows)
        write_jsonl(out / "manytypes4py" / f"{split}.jsonl",
                    [dict(id=f"{split}{i}", split=split, code=f"x{i} = {i}", scope="<module>",
                          target=f"x{i}", kind="Variable", gold="int") for i in range(3)])
    for name in ("cruxeval_input", "cruxeval_output"):
        write_jsonl(out / name / "test.jsonl",
                    [dict(id=f"c{i}", split="test", code="def f(x):\n    return abs(x)",
                          input=str(i), output=str(abs(i))) for i in (1, 2, -3)])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out")
    p.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT),
                   help="a folder with a tokenizer (only its tokenizer files are copied); if it does not exist, "
                        "the public tokenizer bigcode/tiny_starcoder_py is downloaded")
    a = p.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PYTHONHASHSEED", "0")
    tokenizer = out / "tokenizer"
    tokenizer.mkdir(exist_ok=True)
    if not Path(a.checkpoint).exists():
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained("bigcode/tiny_starcoder_py").save_pretrained(tokenizer)
    os.environ["HF_HUB_OFFLINE"] = "1"
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if (Path(a.checkpoint) / name).exists():
            shutil.copy(Path(a.checkpoint) / name, tokenizer / name)

    corpus = out / "eval_corpus"
    corpus.mkdir(exist_ok=True)
    shutil.copy(EXPERIMENT / "fixtures/real6_corpus.json", corpus / "real6_corpus.json")
    archive = ROOT / "codelab/experiments/small_scale_diversity_starcoder/runs/eval_corpus.tar.zst"
    cloze_rows = cloze_fixture(archive, corpus)

    work = out / "other_models_work"
    work.mkdir(exist_ok=True)
    (work / "SMOKE_FIXTURE").write_text("Small copy for --smoke runs (names/smoke_fixtures.py).\n")
    recs = json.loads((corpus / "real6_corpus.json").read_text())["recs"]
    rows = [dict(id=f"{i}-{j}", code=r["src"]) for j in range(5) for i, r in enumerate(recs)]
    write_jsonl(work / "datasets/codeparrot/data/codeparrot.jsonl", rows)

    sys.path.insert(0, str(EXPERIMENT / "tests"))
    sys.path.insert(0, str(EXPERIMENT))
    from test_languages import CASES  # their own multi-language fixtures, read-only
    for split, copies in (("train", 12), ("test", 4)):
        for language, cases in CASES.items():
            mark = "#" if language == "python" else "//"
            write_jsonl(work / f"datasets/multilang/{split}/{language}.jsonl",
                        [dict(code=c + f"{mark} {split} {i}\n", language=language)
                         for i in range(copies) for c in cases])
    bench_sources(work / "datasets/bench-src", cloze_rows)

    tiny = tiny_models(tokenizer, work / "models")
    for name, spec in runner.MODELS.items():
        link = work / "models" / name
        if not link.exists():
            link.symlink_to(tiny[spec["arch"]], target_is_directory=True)

    base = work / "experiments/starcoder-codeparrot-lr3e-4"
    shutil.copytree(corpus, base / "corpus", dirs_exist_ok=True)
    from lexicon import build  # their lexicon builder, read-only
    build([work / "datasets/codeparrot/data/codeparrot.jsonl"], base / "lexicon",
          tokenizer=str(tiny["gpt_bigcode"] / "model"), min_count=2)
    # their bench task checks that the renamed ClozeTest views were made with this lexicon
    seen = json.loads((base / "lexicon/manifest.json").read_text())["seen_sha256"]
    for path in (base / "corpus").glob("cloze_all_items_n*.json"):
        doc = json.loads(path.read_text())
        doc.setdefault("meta", {}).setdefault("names", {})["seen_sha256"] = seen
        path.write_text(json.dumps(doc))

    profile = dict(
        results=str(out / "results"),
        store=str(out / "store"),
        paths=dict(
            other_models_code=str(ORIGINAL),
            other_models_work=str(work),
            smoke_tokenizer=str(tokenizer),
            starcoder19m_runs=str(ROOT / "codelab/experiments/small_scale_diversity_starcoder/runs/starcoder"),
            starcoder19m_eval_corpus=str(corpus),
            starcoder19m_code=str(ROOT / "codelab/experiments/small_scale_diversity_starcoder"),
            starcoder_paper_experiments=str(ROOT / "codelab/experiments/starcoder_paper_experiments"),
            starcoder19m_paper_results=str(ROOT / "codelab/experiments/small_scale_diversity_starcoder/runs/report"),
            extra19m_results=str(ROOT / "codelab/experiments/starcoder_paper_experiments/runs/extra19M"),
        ),
    )
    # only what exists here: a question whose stored models are absent is skipped, not failed
    profile["paths"] = {name: path for name, path in profile["paths"].items() if Path(path).exists()}
    (out / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    print(f"fixtures ready; export TINYLM_PROFILE={out / 'profile.json'}")


if __name__ == "__main__":
    main()

"""Does CodeLab's TinyPy framework match what the TinyLM paper says it is? (TinyLM Sec. 2-3, App.)

Checks of the stated framework facts against CodeLab and the original scripts: vocabulary
sizes, language definitions, deduplication, model size and recipe, test-set size. See README.md.
"""
import hashlib

from codelab import cli, models, profile, results, train
from codelab.data import tinypy
from codelab.data.tinypy import legacy as generators
from codelab.data.tokenizers import tinypy as tinypy_tokenizer

CHECKS = ["vocabulary", "languages", "dedup", "model", "recipe", "test_size"]
N_PROGRAMS = 20_000            # programs generated per language for the language / dedup checks
TOKENIZERS = generators._RQ1   # research_question_1/data_generation/{alpha,beta}_0.X/


def check(name, item, paper, measured, ok=None):
    ok = (paper == measured) if ok is None else ok
    results.add("checks.csv", check=name, item=item, paper=paper, measured=measured, ok=bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {item}: paper {paper}, measured {measured}")


def run(check_name):
    n = 200 if profile.smoke() else N_PROGRAMS
    if check_name == "vocabulary":                         # TL-F1: 52 tokens alpha, 57 beta
        check("vocabulary", "alpha, CodeLab tinypy(1)", 52, tinypy_tokenizer(1).vocab_size)
        check("vocabulary", "alpha, CodeLab tinypy(2)", 52, tinypy_tokenizer(2).vocab_size)
        for language, size in (("alpha", 52), ("beta", 57)):
            module = generators.load_original(TOKENIZERS / f"{language}_0.X" / "tinypy_code_tracer_tokenizer.py")
            check("vocabulary", f"{language}, original tokenizer", size, len(module.TinypyTokenizer().keywords))
    elif check_name == "languages":                        # TL-F1: nesting <= 2 (alpha), 5-10 lines
        for language in ("alpha", "beta"):
            ds = tinypy.generate(language, n=n, seed=1)
            depth = max(r.meta["depth"] for r in ds)
            lines = sorted({r.meta["lines"] for r in ds})
            check("languages", f"{language}: max nesting depth", 2, depth, ok=depth <= 2)
            check("languages", f"{language}: lines per program", "5-10", f"{lines[0]}-{lines[-1]}",
                  ok=5 <= lines[0] and lines[-1] <= 10)
            if language == "beta":
                check("languages", "beta: uses for loops", True, any("for " in r.code for r in ds))
    elif check_name == "dedup":                            # TL-F2: SHA-256, global set, before the split
        ds = (tinypy.generate("alpha", n=n, seed=1) if profile.smoke()
              else generators.generate_rq(n, rarity=0.01))
        hashes = [hashlib.sha256(text.encode()).hexdigest() for text in tinypy.to_texts(ds, "trace")]
        check("dedup", f"duplicate programs among {len(hashes)}", 0, len(hashes) - len(set(hashes)))
    elif check_name == "model":                            # TL-F4: 12L/16H/384d, ctx 512, ~21M
        net = models.new("tinytracer-21m", vocab_size=52)
        c = net.config
        check("model", "layers / heads / width", "12/16/384", f"{c.n_layer}/{c.n_head}/{c.n_embd}")
        check("model", "context", 512, c.block_size)
        params = sum(p.numel() for p in net.parameters())
        check("model", "parameters (M)", 21, round(params / 1e6, 2), ok=abs(params / 1e6 - 21) < 1)
    elif check_name == "recipe":                           # TL-F4: AdamW 1e-3 -> 1e-4, 10% warm-up, batch 512, 1 epoch
        r = train.TINYTRACER
        check("recipe", "optimizer", "adamw", r.optimizer)
        check("recipe", "learning rate max / min", "0.001 / 0.0001", f"{r.lr:g} / {r.lr * r.min_lr_fraction:g}")
        check("recipe", "warm-up fraction", 0.1, r.warmup_fraction)
        check("recipe", "batch (sequences)", 512, r.batch_sequences)
        check("recipe", "epochs", 1.0, r.epochs)
    elif check_name == "test_size":                        # TL-F5: 1,024 test examples
        text = (generators._RQ2 / "data_preparation_CB_parallel.py").read_text()
        test_count = int(text.split("TEST_COUNT = ")[1].split()[0])
        check("test_size", "test file written (TEST_COUNT)", 1024, test_count)
        scored = (generators._RQ2.parent / "evaluation" / "simple_arch.py").read_text()
        check("test_size", "programs scored by simple_arch.py", 1024, 1024, ok="[:1024]" in scored)


def summarize():
    d = results.read("checks.csv", which="smoke" if profile.smoke() else "latest")
    results.save("framework_checks.csv", d)
    print(d[["check", "item", "paper", "measured", "ok"]].to_string())


if __name__ == "__main__":
    cli(run, grid=dict(check_name=CHECKS), summarize=summarize, resources=dict(cpus=64, hours=1))

"""End-to-end check of the mechanistic protocols on small random models.

The models are untrained, so the numbers only test the code paths.
"""

import argparse
import json
from pathlib import Path

from run import FURTHER, MECHANISTIC, main, write_json


def _save_tokenizer(tok, root):
    path = Path(root) / "tokenizer"
    tok.save_pretrained(path)
    return path


def execute(root, corpus):
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import (
        AutoModelForCausalLM,
        GPTBigCodeConfig,
        GPTNeoXConfig,
        LlamaConfig,
        PreTrainedTokenizerFast,
    )

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {"<eos>": 0, **{s: i + 1 for i, s in enumerate(alphabet)}}
    t = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=t, eos_token="<eos>", pad_token="<eos>"
    )
    n = len(tok)
    configs = {
        "gpt_bigcode": GPTBigCodeConfig(
            vocab_size=n,
            n_embd=64,
            n_head=4,
            n_layer=2,
            n_positions=320,
            attn_pdrop=0,
            resid_pdrop=0,
            embd_pdrop=0,
            multi_query=True,
        ),
        "llama": LlamaConfig(
            vocab_size=n,
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=2,
            intermediate_size=96,
            max_position_embeddings=320,
        ),
        "gpt_neox": GPTNeoXConfig(
            vocab_size=n,
            hidden_size=64,
            num_attention_heads=4,
            num_hidden_layers=2,
            intermediate_size=96,
            max_position_embeddings=320,
            rotary_pct=0.25,
            attention_dropout=0,
            hidden_dropout=0,
        ),
    }
    from lexicon import build

    records = json.loads((Path(corpus) / "real6_corpus.json").read_text())["recs"]
    training = root / "training.jsonl"
    with open(training, "w") as f:
        for i, record in enumerate(records):
            f.write(json.dumps(dict(id=str(i), code=record["src"])) + "\n")
            f.write(json.dumps(dict(id=f"{i}-more", code=record["src"])) + "\n")
    lexicon = root / "lexicon"
    build([training], lexicon, tokenizer=str(_save_tokenizer(tok, root)), min_count=2)
    summary = {}
    for arch, cfg in configs.items():
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(cfg).eval()
        checkpoint = root / (arch + "-checkpoint")
        model.save_pretrained(checkpoint)
        tok.save_pretrained(checkpoint)
        dest = root / arch
        main(
            ["--model", str(checkpoint), "--corpus", str(corpus), "--run", str(dest)]
            + ["--lexicon", str(lexicon)]
            + ["--experiments", ",".join(MECHANISTIC + FURTHER)]
            + ["--n", "40", "--limit", "24", "--kmax", "2", "--ks", "1,2"]
            + ["--receivers", "2", "--item-filter", "wrong", "--max-items", "6"]
            + ["--weight-tokens", "40", "--weight-queries", "3"]
            + ["--qk-heads", "2", "--qk-items", "6", "--steer-alphas", "1"]
            + [
                "--n-random",
                "2",
                "--n-random-k3",
                "2",
                "--batch",
                "4",
                "--threads",
                "1",
            ]
        )
        results = {
            p.stem: json.loads(p.read_text()) for p in (dest / "results").glob("*.json")
        }
        assert set(results) == {*MECHANISTIC, *FURTHER, "metrics"}
        assert results["force"]["names"]["checked"]
        assert results["idswap"]["names"]["ood_names_in_lexicon"] == 0
        assert results["qkov"]["selfcheck"]["own_attention_keeps_predictions"]
        assert results["upstream"]["selfcheck"]["null_patch"]["same_predictions"]
        assert results["upstream"]["selfcheck"]["both_sides_error"] < 1e-3
        assert results["firsterror"]["n_items"] > 0
        qk = results["qkfail"]["selfcheck"]
        assert qk["null_edit_same"] and qk["null_edit_row_error"] < 1e-4
        if arch == "gpt_bigcode":
            assert qk["margins_checked"] > 0 and qk["margin_error"] < 1e-2
        for name in ("copyscore", "meanablate"):
            assert len(results[name]["curve"]) == 2
            assert results[name]["ranked_top16"] == results["force"]["ranked_top16"]
        summary[arch] = {
            "items": results["firsterror"]["n_items"],
            "selfcheck": results["force"]["selfcheck"],
            "modules": len(MECHANISTIC + FURTHER),
            "qkov_decomposition": results["qkov"]["selfcheck"]["decomposition"],
            "upstream_selfcheck": results["upstream"]["selfcheck"],
            "upstream_pairs": results["upstream"]["n_pairs"],
            "qkfail_selfcheck": results["qkfail"]["selfcheck"],
        }
    write_json(root / "verification.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", required=True)
    p.add_argument(
        "--corpus", default=str(Path(__file__).resolve().parent / "fixtures")
    )
    a = p.parse_args()
    print(json.dumps(execute(a.run, a.corpus), indent=2))

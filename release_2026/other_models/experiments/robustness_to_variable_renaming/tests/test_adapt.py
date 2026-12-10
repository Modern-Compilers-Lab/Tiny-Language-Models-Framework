"""Tests of the adaptation with low-rank adapters and reference tokens: the adapters and the
new rows change nothing until trained, merging reproduces the adapted model, only the new
parameters are trained, and a short run on a small model of each architecture lowers the loss
and saves a checkpoint that loads like any other."""

import json

import pytest
import torch

from test_alias import slot_tokenizer
from test_followup import SOURCE
from test_pointer import toy_tokenizer

IDS = torch.tensor([[1, 3, 7, 8, 2, 9, 4, 6, 5, 11], [4, 8, 1, 2, 3, 5, 7, 7, 2, 2]])


def small(arch, vocab):
    from transformers import AutoModelForCausalLM, GPTBigCodeConfig, LlamaConfig, Qwen2Config

    config = dict(
        gpt_bigcode=lambda: GPTBigCodeConfig(vocab_size=vocab, n_embd=64, n_head=4, n_layer=2, n_positions=128,
                                             attn_pdrop=0, resid_pdrop=0, embd_pdrop=0, multi_query=True),
        llama=lambda: LlamaConfig(vocab_size=vocab, hidden_size=64, num_attention_heads=4, num_key_value_heads=2,
                                  num_hidden_layers=2, intermediate_size=96, max_position_embeddings=128),
        qwen2=lambda: Qwen2Config(vocab_size=vocab, hidden_size=64, num_attention_heads=4, num_key_value_heads=2,
                                  num_hidden_layers=2, intermediate_size=96, max_position_embeddings=128,
                                  tie_word_embeddings=True),
    )[arch]()
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(config).eval()


@pytest.mark.parametrize("arch", ["gpt_bigcode", "llama", "qwen2"])
def test_adapters_start_as_the_model_and_merge_exactly(arch):
    from adapt import add_adapters, merge_adapters

    model = small(arch, 40)
    with torch.no_grad():
        before = model(IDS).logits
    head = model.get_output_embeddings()
    wrapped = add_adapters(model, rank=4, alpha=8.0, skip=[head])
    # Every linear layer of the blocks is adapted, and the output layer is not.
    assert len(wrapped) >= 8 and model.get_output_embeddings() is head
    with torch.no_grad():
        torch.testing.assert_close(model(IDS).logits, before, atol=1e-6, rtol=0)
        for _, _, m in wrapped:
            m.B.normal_(0, 0.05)
        adapted = model(IDS).logits
    assert (adapted - before).abs().max() > 1e-3
    merge_adapters(wrapped)
    assert not any("Adapted" in type(m).__name__ for m in model.modules())
    with torch.no_grad():
        torch.testing.assert_close(model(IDS).logits, adapted, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("arch,tied", [("llama", False), ("qwen2", True)])
def test_new_rows_train_alone_and_merge_exactly(arch, tied):
    from adapt import NewRows

    model = small(arch, 40)
    for p in model.parameters():
        p.requires_grad_(False)
    assert (model.get_output_embeddings().weight is model.get_input_embeddings().weight) == tied
    frozen = {k: v.clone() for k, v in model.state_dict().items()}
    rows, merge = NewRows.attach(model, 30, tied)
    assert len(rows) == (1 if tied else 2) and rows[0].shape == (10, 64)
    ids = IDS.clone()
    ids[:, 3] = 33  # a new token in the input
    with torch.no_grad():
        start = model(ids).logits
    optimizer = torch.optim.SGD(rows, lr=0.5)
    for _ in range(3):
        optimizer.zero_grad()
        logits = model(ids).logits
        torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 40), ids[:, 1:].reshape(-1)).backward()
        optimizer.step()
    # The model itself did not move; the rows did.
    for k, v in model.state_dict().items():
        if k in frozen:
            torch.testing.assert_close(v, frozen[k], atol=0, rtol=0)
    assert all(float(r.abs().max()) > 0 for r in rows)
    with torch.no_grad():
        trained = model(ids).logits
    assert (trained - start).abs().max() > 1e-4
    merge()
    with torch.no_grad():
        torch.testing.assert_close(model(ids).logits, trained, atol=2e-5, rtol=1e-4)
    changed = model.get_input_embeddings().weight - frozen[[k for k in frozen if "embed" in k or "wte" in k][0]]
    assert float(changed[:30].abs().max()) == 0.0 and float(changed[30:].abs().max()) > 0


def test_blocks_join_documents_with_eos(tmp_path):
    from adapt import blocks_of

    tok = toy_tokenizer()
    path = tmp_path / "data.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for code in ("abc", "", "defgh", "ij"):
            f.write(json.dumps(dict(code=code)) + "\n")
    blocks = blocks_of(path, tok, docs=10, max_len=4)
    eos = tok.eos_token_id
    flat = [int(t) for b in blocks for t in b]
    text = tok("abc")["input_ids"] + [eos] + tok("defgh")["input_ids"] + [eos] + tok("ij")["input_ids"] + [eos]
    assert all(len(b) == 4 for b in blocks) and flat == text[: len(flat)] and len(text) - len(flat) < 4
    assert len(blocks_of(path, tok, docs=1, max_len=4)) == 1
    assert [int(t) for t in blocks_of(path, tok, docs=10, max_len=4, skip=2)[0]] == tok("defg")["input_ids"]


@pytest.mark.parametrize("arch", ["gpt_bigcode", "llama", "qwen2"])
def test_a_short_adaptation_learns_the_reference_tokens(tmp_path, arch):
    """Documents in which every local is a reference token; a model that has never seen them."""
    import slots as S
    from adapt import adapt, build_parser
    from transform import slot_document
    from transformers import AutoModelForCausalLM, AutoTokenizer

    toy = toy_tokenizer()
    model = small(arch, len(toy))
    source = tmp_path / "source"
    model.save_pretrained(source)
    toy.save_pretrained(source)
    data = tmp_path / "data.jsonl"
    code = slot_document(SOURCE, 1.0, seed=2)[0]
    with open(data, "w", encoding="utf-8") as f:
        for _ in range(40):
            f.write(json.dumps(dict(code=code)) + "\n")
    out = tmp_path / "out"
    args = build_parser().parse_args([
        "--model", str(source), "--data", str(data), "--out", str(out), "--slots", "--docs", "40",
        "--max-len", "96", "--steps", "40", "--batch", "4", "--micro-batch", "4", "--lr", "0.01",
        "--rows-lr", "0.05", "--warmup", "4", "--rank", "4", "--alpha", "8", "--eval-blocks", "4",
        "--eval-every", "20", "--dtype", "float32", "--device", "cpu",
    ])
    report = adapt(args)
    # The bare tokens, the tokens after a space and the two brackets; twice when the output
    # layer has its own rows.
    assert report["new_rows"] in (2 * S.COUNT + 2, 2 * (2 * S.COUNT + 2))
    assert report["eval_loss"] < report["eval_loss_before"] - 0.3
    assert report["history"][-1]["step"] == 40
    saved = AutoModelForCausalLM.from_pretrained(out / "model")
    tok = AutoTokenizer.from_pretrained(out / "model")
    ids = S.slot_ids(tok)
    # (Some versions of the library reload the toy tokenizer of a Qwen2 folder with one more
    # token of their own, so the tokenizer may be one longer than the embedding.)
    assert ids is not None and len(toy) + 2 * S.COUNT + 2 <= saved.get_input_embeddings().num_embeddings
    assert max(ids + S.spaced_ids(tok) + S.spelling_ids(tok)) < saved.get_input_embeddings().num_embeddings
    # The saved model is an ordinary one: no adapter is left, and it has learnt the tokens.
    assert not any("Adapted" in type(m).__name__ for m in saved.modules())
    block = torch.tensor([tok(code)["input_ids"][:96]])
    with torch.no_grad():
        logits = saved(block).logits[0, :-1]
    target = block[0, 1:]
    either = set(ids + S.spaced_ids(tok))
    is_slot = torch.tensor([int(t) in either for t in target])
    assert is_slot.sum() > 5
    loss = torch.nn.functional.cross_entropy(logits, target)
    assert float(loss) == pytest.approx(report["eval_loss"], abs=0.6)
    assert json.loads((out / "results" / "training.json").read_text())["tied_embeddings"] == report["tied_embeddings"]

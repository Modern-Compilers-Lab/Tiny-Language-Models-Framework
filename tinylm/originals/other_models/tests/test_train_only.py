"""Training one part of a model: only that part moves, also inside a shared matrix."""

import pytest
import torch

from other_models.models import build_config
from other_models.training import PARTS, parameter_parts, restrict_training, validate_config


def small(arch, **options):
    from transformers import AutoModelForCausalLM

    torch.manual_seed(0)
    cfg = build_config(arch, 50, hidden=16, layers=2, heads=2, context=32, **options)
    for name in ("attn_pdrop", "resid_pdrop", "embd_pdrop", "attention_dropout", "hidden_dropout"):
        if hasattr(cfg, name):
            setattr(cfg, name, 0.0)
    return AutoModelForCausalLM.from_config(cfg)


def one_step(model, parts):
    trained = restrict_training(model, parts)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.0)
    ids = torch.randint(0, 50, (3, 12), generator=torch.Generator().manual_seed(1))
    for _ in range(2):
        optimizer.zero_grad()
        model(input_ids=ids, labels=ids).loss.backward()
        optimizer.step()
    moved = {n: (p.detach() - before[n]).abs() for n, p in model.named_parameters()}
    return trained, moved


@pytest.mark.parametrize(
    "arch,options",
    [("gpt_bigcode", {}), ("gpt_bigcode", {"multi_query": False}), ("llama", {}), ("gpt_neox", {})],
)
@pytest.mark.parametrize("parts", [["qk"], ["ov"], ["mlp"], ["embeddings", "norms"], ["qk", "ov"]])
def test_only_the_chosen_parts_move(arch, options, parts):
    model = small(arch, **options)
    assigned = parameter_parts(model)
    trained, moved = one_step(model, parts)
    expected = 0
    for name, change in moved.items():
        part = assigned[name]
        if isinstance(part, dict):
            for key, mask in part.items():
                rows = change[mask]
                if key in parts:
                    assert float(rows.max()) > 0, (name, key)
                    expected += rows.numel()
                else:
                    assert float(rows.max()) == 0, (name, key)
        elif part in parts:
            assert float(change.max()) > 0, name
            expected += change.numel()
        else:
            assert float(change.max()) == 0, name
    assert trained == expected > 0


@pytest.mark.parametrize("options", [{}, {"multi_query": False}])
def test_rows_marked_as_values_do_not_change_where_attention_goes(options):
    model = small("gpt_bigcode", **options).eval()
    model.config._attn_implementation = "eager"
    ids = torch.randint(0, 50, (2, 10), generator=torch.Generator().manual_seed(2))
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        base = model(ids, output_attentions=True)
        for name, part in parameter_parts(model).items():
            if isinstance(part, dict) and ".h.0." in name:
                parameters[name][part["ov"]] += 0.5
        changed = model(ids, output_attentions=True)
    torch.testing.assert_close(changed.attentions[0], base.attentions[0], atol=1e-6, rtol=1e-5)
    assert (changed.logits - base.logits).abs().max() > 1e-3


def test_every_parameter_has_a_part_and_recipes_are_checked():
    for arch in ("gpt_bigcode", "llama", "gpt_neox"):
        found = set()
        for part in parameter_parts(small(arch)).values():
            found |= set(part) if isinstance(part, dict) else {part}
        assert found == set(PARTS)
    with pytest.raises(ValueError, match="train_only takes"):
        validate_config(dict(train_only=["heads"], weight_decay=0))
    with pytest.raises(ValueError, match="weight_decay 0"):
        validate_config(dict(train_only=["qk"], weight_decay=0.1))
    validate_config(dict(train_only=["qk"], weight_decay=0))
    with pytest.raises(ValueError, match="train_only takes"):
        restrict_training(small("llama"), [])


def test_fine_tuning_one_part_through_the_trainer(tmp_path):
    """Two runs of the trainer: a model, then a continuation that may only move queries and keys."""
    import json

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

    from other_models.training import train

    words = ["<eos>", "<unk>", "def", "return", "value", "other", "=", "+", "(", ")", ":"]
    tokenizer = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, bos_token="<eos>", eos_token="<eos>", pad_token="<eos>",
        unk_token="<unk>",
    ).save_pretrained(tmp_path / "tokenizer")
    data = tmp_path / "train.jsonl"
    code = "def value ( other ) : return value + other = value"
    data.write_text(json.dumps(dict(code=code, split="train")) + "\n", encoding="utf-8")
    config = dict(
        arch="gpt_bigcode", dataset="codeparrot", data=str(data),
        tokenizer=str(tmp_path / "tokenizer"),
        model=dict(hidden=32, heads=2, layers=2, context=32),
        steps=2, batch_size=2, micro_batch=1, max_len=24, warmup=0, device="cpu", threads=1,
        save_every=10, weight_decay=0.0, lr=1e-2,
    )
    train(config, tmp_path / "first")
    with pytest.raises(ValueError, match="weight_decay 0"):
        train(dict(config, train_only=["qk"], weight_decay=0.1), tmp_path / "refused")
    tuned = dict(config, pretrained=str(tmp_path / "first/model"), train_only=["qk"])
    report = train(tuned, tmp_path / "second")
    assert report["config"]["train_only"] == ["qk"]
    before = AutoModelForCausalLM.from_pretrained(tmp_path / "first/model")
    after = AutoModelForCausalLM.from_pretrained(tmp_path / "second/model")
    assigned = parameter_parts(before)
    moved_qk = 0.0
    for (name, p), (_, q) in zip(before.named_parameters(), after.named_parameters()):
        change = (p - q).abs()
        part = assigned[name]
        if isinstance(part, dict):
            assert float(change[part["ov"]].max()) == 0, name
            moved_qk = max(moved_qk, float(change[part["qk"]].max()))
        else:
            assert float(change.max()) == 0, name
    assert moved_qk > 0

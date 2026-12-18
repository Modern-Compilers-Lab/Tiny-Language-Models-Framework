"""Causal training with bounded RAM, independent of the original framework."""

import json
import random
import time
from pathlib import Path

from .models import (
    TOKENIZER,
    build_config,
    resolve_arch,
    resolve_dataset,
    resolve_device,
)
from .runtime import digest, read_jsonl, write_json


def encode_training_rows(tok, rows, max_len, supervised=False):
    """Keep every answer token, mask prompt loss, append EOS for supervised tasks."""
    if max_len < 2:
        raise ValueError("max_len must be at least two")
    if not supervised:
        # Keep the batched tokenizer contract used by experiment token caches.
        encoded = tok(
            [r["code"] for r in rows],
            truncation=True,
            max_length=max_len,
            add_special_tokens=False,
        )["input_ids"]
        ids = [seq for seq in encoded if len(seq) > 1]
        return ids, ids
    ids, labels = [], []
    for row in rows:
        if supervised:
            if row.get("split") != "train":
                raise ValueError("fine-tuning accepts train rows only")
            prefix = row["prompt"].rstrip()
            whitespace = row["prompt"][len(prefix) :]
            pre = tok.encode(prefix, add_special_tokens=False) or [
                tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
            ]
            ans = tok.encode(whitespace + row["target"], add_special_tokens=False)
            if not ans:
                raise ValueError("empty supervised target")
            if tok.eos_token_id is not None:
                ans.append(tok.eos_token_id)
            if len(ans) >= max_len:
                raise ValueError(
                    "supervised target exceeds context; raise max_len or use shorter examples"
                )
            pre = pre[-(max_len - len(ans)) :]
            ids.append(pre + ans)
            labels.append([-100] * len(pre) + ans)
    return ids, labels


def training_sequences(
    tokenizer, path, max_len, rng, shuffle_buffer=1024, supervised=False
):
    """Read one epoch, keeping only a bounded buffer of tokenized documents."""
    buffer = []
    for row in read_jsonl(path):
        if row.get("split", "train") != "train":
            raise ValueError("Training data must contain train rows only")
        if not supervised and not isinstance(row.get("code"), str):
            raise ValueError("Training JSONL rows require a string 'code' field")
        ids, labels = encode_training_rows(tokenizer, [row], max_len, supervised)
        if not ids:
            continue
        buffer.append((ids[0], labels[0]))
        if len(buffer) >= shuffle_buffer:
            yield buffer.pop(rng.randrange(len(buffer)))
    rng.shuffle(buffer)
    yield from buffer


PRECISIONS = ("float32", "bfloat16", "float16", "auto")
SCHEDULES = ("constant", "cosine")
# Dropout fields of the three model configurations.
DROPOUTS = (
    "attn_pdrop",
    "resid_pdrop",
    "embd_pdrop",
    "attention_dropout",
    "hidden_dropout",
)


# Parts of a model that a recipe can train alone (train_only); everything else is frozen.
PARTS = ("qk", "ov", "mlp", "embeddings", "norms")


def parameter_parts(model):
    """For every parameter: its part, or a dict part -> boolean row mask when one matrix
    holds queries, keys and values together (GPT-BigCode and GPT-NeoX)."""
    import torch

    c = model.config
    heads, width = c.num_attention_heads, c.hidden_size
    d = width // heads
    out = {}
    for name, p in model.named_parameters():
        if "c_attn" in name or "query_key_value" in name:
            rows = torch.arange(p.shape[0])
            if getattr(c, "multi_query", False):
                # One query per head, then a single shared key and a single shared value.
                value = rows >= width + d
            else:
                # Per head: query, key, value, each of the head dimension.
                value = rows % (3 * d) >= 2 * d
            out[name] = dict(qk=~value, ov=value)
        elif any(k in name for k in ("q_proj", "k_proj")):
            out[name] = "qk"
        elif any(k in name for k in ("v_proj", "o_proj", "attn.c_proj", "attention.dense")):
            out[name] = "ov"
        elif ".mlp." in name:
            out[name] = "mlp"
        elif any(
            k in name for k in ("wte", "wpe", "embed_tokens", "embed_in", "embed_out", "lm_head")
        ):
            out[name] = "embeddings"
        elif any(k in name for k in ("ln_", "layernorm", "layer_norm", ".norm.")):
            out[name] = "norms"
        else:
            raise ValueError(f"Parameter {name} belongs to no known part")
    return out


def restrict_training(model, parts):
    """Freeze every parameter outside the named parts; return the number of trained values.

    A matrix that is only partly trained keeps its gradient on the trained rows.
    """
    parts = set(parts)
    if not parts or not parts <= set(PARTS):
        raise ValueError(f"train_only takes a list of: {', '.join(PARTS)}")
    trained = 0
    assigned = parameter_parts(model)
    for name, p in model.named_parameters():
        part = assigned[name]
        if isinstance(part, dict):
            chosen = [mask for key, mask in part.items() if key in parts]
            if not chosen:
                p.requires_grad_(False)
                continue
            keep = chosen[0].clone()
            for mask in chosen[1:]:
                keep |= mask
            if not bool(keep.all()):
                shape = (-1,) + (1,) * (p.dim() - 1)
                rows = keep.reshape(shape).to(p.device)
                p.register_hook(lambda g, m=rows: g * m.to(g.dtype))
            trained += int(keep.sum()) * (p[0].numel() if p.dim() > 1 else 1)
        elif part in parts:
            trained += p.numel()
        else:
            p.requires_grad_(False)
    return trained


def validate_config(config):
    """Reject invalid recipes before any automatic dataset download."""
    if config.get("train_only") is not None:
        chosen = config["train_only"]
        if not isinstance(chosen, list) or not chosen or not set(chosen) <= set(PARTS):
            raise ValueError(f"train_only takes a list of: {', '.join(PARTS)}")
        if config.get("weight_decay", 0.01) != 0:
            # Decoupled weight decay would also shrink the frozen rows of a shared matrix.
            raise ValueError("train_only needs weight_decay 0")
    steps, batch_size, micro = (
        config.get(k, default)
        for k, default in (("steps", 20000), ("batch_size", 16), ("micro_batch", 1))
    )
    if (
        min(
            steps,
            batch_size,
            micro,
            config.get("save_every", 2000),
            config.get("shuffle_buffer", 1024),
            config.get("threads", 4),
        )
        < 1
    ):
        raise ValueError(
            "steps, batch sizes, save_every, shuffle_buffer, and threads must be positive"
        )
    if batch_size % micro:
        raise ValueError("batch_size must be divisible by micro_batch")
    if (
        config.get("max_len", 320) < 2
        or config.get("lr", 3e-4) <= 0
        or config.get("warmup", 2000) < 0
    ):
        raise ValueError("Invalid max_len, learning rate, or warmup")
    if config.get("precision", "float32") not in PRECISIONS:
        raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}")
    if config.get("schedule", "constant") not in SCHEDULES:
        raise ValueError(f"schedule must be one of {', '.join(SCHEDULES)}")
    if not 0 <= config.get("final_lr_ratio", 0.1) <= 1:
        raise ValueError("final_lr_ratio must be between 0 and 1")
    betas = config.get("betas", [0.9, 0.999])
    if len(betas) != 2 or not all(0 <= b < 1 for b in betas):
        raise ValueError("betas must be two numbers in [0, 1)")
    if config.get("weight_decay", 0.01) < 0 or config.get("eval_blocks", 0) < 0:
        raise ValueError("weight_decay and eval_blocks must be nonnegative")
    if not 0 <= config.get("dropout", 0) < 1:
        raise ValueError("dropout must be in [0, 1)")
    if config.get("packed") and config.get("supervised"):
        raise ValueError("Packed data is for pretraining, not supervised rows")


def learning_rate(config, step):
    """Linear warmup, then a constant rate or a cosine decay to final_lr_ratio."""
    import math

    base, warmup = config.get("lr", 3e-4), config.get("warmup", 2000)
    if config.get("schedule", "constant") == "constant":
        return base * min(1, (step + 1) / max(warmup, 1))
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(config.get("steps", 20000) - warmup, 1)
    final = config.get("final_lr_ratio", 0.1)
    return base * (final + (1 - final) * 0.5 * (1 + math.cos(math.pi * progress)))


def resolve_precision(precision, device):
    """auto picks bfloat16 where the GPU has it, float16 on older GPUs, float32 on CPU."""
    import torch

    cuda = device.startswith("cuda")
    if precision == "auto":
        if not cuda:
            return "float32"
        return "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    if precision == "bfloat16" and cuda and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support bfloat16")
    if precision == "float16" and not cuda:
        raise ValueError("float16 training needs a GPU")
    return precision


def train(config, run, resume=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = dict(config)
    config["arch"] = resolve_arch(config["arch"])
    if not config.get("benchmark"):
        config["dataset"] = resolve_dataset(config["arch"], config.get("dataset"))
    validate_config(config)
    steps, batch_size, micro = (
        config.get(k, default)
        for k, default in (("steps", 20000), ("batch_size", 16), ("micro_batch", 1))
    )
    max_len = config.get("max_len", 320)
    save_every = config.get("save_every", 2000)
    buffer_size = config.get("shuffle_buffer", 1024)
    device = resolve_device(config.get("device", "auto"))
    precision = resolve_precision(config.get("precision", "float32"), device)
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(config.get("threads", 4))
    seed = config.get("seed", 2)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    data = Path(config["data"])
    if not data.is_file():
        raise FileNotFoundError(data)
    run = Path(run)
    state_path = run / "checkpoints" / "last" / "state.pt"
    if resume and not config.get("packed"):
        raise ValueError("Resuming needs packed data, whose order follows the step")
    if (
        (run / "model/config.json").exists()
        or (run / "results/training.json").exists()
        or (state_path.exists() and not resume)
    ):
        raise ValueError("Training output already exists; choose a new run directory")
    run.mkdir(parents=True, exist_ok=True)
    for sub in ("logs", "results", "cache"):
        (run / sub).mkdir(exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        config.get("tokenizer", TOKENIZER), cache_dir=str(run / "cache")
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer requires a PAD or EOS token")
    tokenizer.padding_side = "right"
    if config.get("pretrained"):
        model = AutoModelForCausalLM.from_pretrained(config["pretrained"])
    else:
        model_config = build_config(
            config["arch"],
            len(tokenizer),
            config.get("scale", "small"),
            **config.get("model", {}),
        )
        model_config.bos_token_id = tokenizer.bos_token_id
        model_config.eos_token_id = tokenizer.eos_token_id
        model_config.pad_token_id = tokenizer.pad_token_id
        if "dropout" in config:
            for name in DROPOUTS:
                if hasattr(model_config, name):
                    setattr(model_config, name, config["dropout"])
        model = AutoModelForCausalLM.from_config(model_config)
    if model.config.model_type != config["arch"]:
        raise ValueError(
            "Checkpoint architecture does not match requested architecture"
        )
    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        raise ValueError("Checkpoint/tokenizer vocabulary mismatch")
    max_len = min(max_len, model.config.max_position_embeddings)
    if max_len < 2:
        raise ValueError("Model context must be at least two tokens")
    model.to(device).train()
    model.config.use_cache = False
    if config.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable()
    decay = config.get("weight_decay", 0.01)
    if config.get("train_only"):
        trained = restrict_training(model, config["train_only"])
        print(
            json.dumps(dict(train_only=config["train_only"], trained_values=trained)), flush=True
        )
    params = [p for p in model.parameters() if p.requires_grad]
    trained_params = params
    if config.get("exclude_1d_from_decay", False):
        # Norm weights and biases keep their scale; only matrices decay.
        params = [
            dict(params=[p for p in params if p.dim() > 1], weight_decay=decay),
            dict(params=[p for p in params if p.dim() <= 1], weight_decay=0.0),
        ]
    optimizer = torch.optim.AdamW(
        params,
        lr=config.get("lr", 3e-4),
        betas=tuple(config.get("betas", [0.9, 0.999])),
        weight_decay=decay,
        fused=device.startswith("cuda"),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "float16")
    config["data"] = str(data.resolve())
    if config.get("packed"):
        config["packed"] = str(Path(config["packed"]).resolve())
    data_hash = digest(data)
    packed = None
    if config.get("packed"):
        from .packing import PackedTokens

        packed = PackedTokens(config["packed"], max_len, config.get("eval_blocks", 0))
        meta = packed.manifest
        if meta["data_sha256"] != data_hash:
            raise ValueError("Packed tokens were made from another training file")
        if (meta["vocab_size"], meta["eos_token_id"]) != (
            len(tokenizer),
            tokenizer.eos_token_id,
        ):
            raise ValueError("Packed tokens were made with another tokenizer")
    first_step = 0
    if resume:
        saved = json.loads((run / "config.json").read_text(encoding="utf-8"))
        if saved != json.loads(json.dumps(config)):
            raise ValueError("Resume config differs from the saved run config")
        if state_path.exists():
            state = torch.load(state_path, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            # A bfloat16 run saves an empty scaler; a float16 resume starts a new one.
            if state["scaler"]:
                scaler.load_state_dict(state["scaler"])
            # map_location moved the RNG states to the GPU; both setters need CPU tensors.
            torch.set_rng_state(state["rng"].cpu())
            if state["cuda_rng"] is not None and device.startswith("cuda"):
                torch.cuda.set_rng_state(state["cuda_rng"].cpu())
            first_step = state["step"]
            print(json.dumps(dict(resumed_from=first_step)), flush=True)
    else:
        write_json(run / "config.json", config)

    def infinite_sequences():
        while True:
            count = 0
            for ids in training_sequences(
                tokenizer,
                data,
                max_len,
                rng,
                buffer_size,
                config.get("supervised", False),
            ):
                count += 1
                yield ids
            if not count:
                raise ValueError("No trainable sequences in the training data")

    sequences = None if packed else infinite_sequences()
    accumulation = batch_size // micro
    autocast = dict(
        device_type=torch.device(device).type,
        dtype=torch.float16 if precision == "float16" else torch.bfloat16,
        enabled=precision in ("bfloat16", "float16"),
    )

    def micro_batch(step, index):
        if packed is not None:
            # The position in the stream depends only on the step, so a resumed run
            # reads the same blocks as an uninterrupted one.
            rows = packed.train_batch(step * batch_size + index * micro, micro, seed)
            ids = torch.from_numpy(rows).to(device, non_blocking=True)
            return dict(input_ids=ids), ids
        chosen = [next(sequences) for _ in range(micro)]
        batch = tokenizer.pad(
            {"input_ids": [ids for ids, _ in chosen]},
            padding=True,
            return_tensors="pt",
        )
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = torch.full_like(batch["input_ids"], -100)
        for row, (_, label_ids) in enumerate(chosen):
            labels[row, : len(label_ids)] = torch.tensor(label_ids, device=device)
        return batch, labels

    def evaluate():
        """Mean loss on the held-out blocks, or None without them."""
        if packed is None or not packed.eval_blocks:
            return None
        model.eval()
        total = count = 0
        with torch.no_grad():
            for rows in packed.eval_batches(micro):
                ids = torch.from_numpy(rows).to(device)
                with torch.autocast(**autocast):
                    total += float(model(input_ids=ids, labels=ids).loss) * len(rows)
                count += len(rows)
        model.train()
        return total / count

    def save_state(step):
        state_path.parent.mkdir(parents=True, exist_ok=True)
        partial = state_path.with_suffix(".partial")
        torch.save(
            dict(
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scaler=scaler.state_dict(),
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state()
                if device.startswith("cuda")
                else None,
                step=step,
            ),
            partial,
        )
        partial.replace(state_path)

    def log(record):
        print(json.dumps(record), flush=True)
        with (run / "logs/training.jsonl").open("a", encoding="utf-8") as output:
            output.write(json.dumps(record) + "\n")

    started = time.time()
    tokens_seen = 0
    loss_value = eval_loss = None
    for step in range(first_step, steps):
        optimizer.zero_grad(set_to_none=True)
        loss_value = 0.0
        for index in range(accumulation):
            batch, labels = micro_batch(step, index)
            tokens_seen += int(labels.ne(-100).sum())
            with torch.autocast(**autocast):
                loss = model(**batch, labels=labels).loss / accumulation
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            scaler.scale(loss).backward()
            loss_value += float(loss.detach())
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trained_params, 1.0)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(config, step)
        scaler.step(optimizer)
        scaler.update()
        if (step + 1) % 100 == 0 or step + 1 == steps:
            elapsed = time.time() - started
            log(
                dict(
                    step=step + 1,
                    loss=loss_value,
                    lr=learning_rate(config, step),
                    seconds=elapsed,
                    tokens_per_second=round(tokens_seen / max(elapsed, 1e-9)),
                    **(
                        dict(
                            gpu_peak_gib=round(
                                torch.cuda.max_memory_allocated() / 2**30, 2
                            )
                        )
                        if device.startswith("cuda")
                        else {}
                    ),
                )
            )
        if (step + 1) % save_every == 0 and step + 1 < steps:
            checkpoint = run / "checkpoints" / f"step-{step + 1}"
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            if packed is not None:
                save_state(step + 1)
            eval_loss = evaluate()
            if eval_loss is not None:
                log(dict(step=step + 1, eval_loss=eval_loss))
    eval_loss = evaluate()
    if eval_loss is not None:
        log(dict(step=steps, eval_loss=eval_loss))
    model.config.use_cache = True
    model.save_pretrained(run / "model")
    tokenizer.save_pretrained(run / "model")
    report = dict(
        config=config,
        parameters=sum(p.numel() for p in model.parameters()),
        steps=steps,
        seconds=time.time() - started,
        final_loss=loss_value,
        eval_loss=eval_loss,
        precision=precision,
        data_sha256=data_hash,
    )
    write_json(run / "results/training.json", report)
    return report

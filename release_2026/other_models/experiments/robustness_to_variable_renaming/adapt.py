"""Adapt a trained or published causal language model to reference tokens with adapters.

The weights of the model stay frozen. A low-rank update is added to every linear layer of its
blocks, whatever the architecture, and, when reference tokens are asked for (--slots), rows
for them are added to the input and output embeddings and trained. The data is a JSONL of
documents with a "code" field, for example a training set made by transform.py in the mode
slots (reference tokens for half of the local variables) or halfvar (random names, the
comparison). After training the updates are merged into the weights and the model is saved as
an ordinary checkpoint with its tokenizer, so that every experiment of this folder runs on it
unchanged. Without reference tokens in its input the adapted model can be bypassed entirely:
the original weights are untouched on disk.

Example:
    python adapt.py --model Qwen2.5-Coder-1.5B --data codeparrot-slots/data/codeparrot.jsonl \
        --slots --out runs/qwen-1.5b-slots --steps 2000
"""

import argparse
import json
import math
import random
import sys
import time
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True, help="Hugging Face folder of the model to adapt")
    p.add_argument("--data", required=True, help="training JSONL with a 'code' field")
    p.add_argument("--out", required=True, help="output folder; the model goes to <out>/model")
    p.add_argument("--slots", action="store_true", help="add the reference tokens to the tokenizer")
    p.add_argument("--docs", type=int, default=12000, help="documents read from the start of the data")
    p.add_argument("--skip-docs", type=int, default=0, help="documents skipped first")
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=8, help="blocks per optimizer step")
    p.add_argument("--micro-batch", type=int, default=8, help="blocks per forward pass")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rows-lr", type=float, default=1e-3, help="learning rate of the new embedding rows")
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--eval-blocks", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--bos", action="store_true", help="start every block with the BOS token")
    p.add_argument("--checkpointing", action="store_true", help="gradient checkpointing, for large models")
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument("--device", default="cuda")
    return p


class LowRank:
    """Namespace: the adapter of one linear layer, y = W x + (alpha / rank) B A x."""

    @staticmethod
    def wrap(linear, rank, alpha):
        import torch
        from torch import nn

        class Adapted(nn.Module):
            def __init__(self):
                super().__init__()
                self.base = linear
                self.scale = alpha / rank
                device = linear.weight.device
                self.A = nn.Parameter(torch.empty(rank, linear.in_features, device=device))
                self.B = nn.Parameter(torch.zeros(linear.out_features, rank, device=device))
                nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

            def forward(self, x):
                out = self.base(x)
                # The update is computed in float32 whatever the precision of the model.
                update = (x.to(self.A.dtype) @ self.A.T) @ self.B.T
                return out + (self.scale * update).to(out.dtype)

            @torch.no_grad()
            def merged(self):
                delta = (self.B @ self.A) * self.scale
                self.base.weight += delta.to(self.base.weight.dtype)
                return self.base

        return Adapted()


def add_adapters(model, rank, alpha, skip=()):
    """Wrap every linear layer of the model except those in `skip` (the output embedding).
    Returns the wrappers."""
    from torch import nn

    skip = {id(m) for m in skip}
    wrapped = []
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and id(child) not in skip:
                adapted = LowRank.wrap(child, rank, alpha)
                setattr(parent, name, adapted)
                wrapped.append((parent, name, adapted))
    if not wrapped:
        raise ValueError("The model has no linear layer to adapt")
    return wrapped


def merge_adapters(wrapped):
    for parent, name, adapted in wrapped:
        setattr(parent, name, adapted.merged())


class NewRows:
    """Trainable rows for tokens added to a frozen embedding (input) and to a frozen output
    layer. With tied embeddings the same rows serve both."""

    @staticmethod
    def attach(model, start, tied):
        import torch
        from torch import nn

        embedding = model.get_input_embeddings()
        head = model.get_output_embeddings()
        count = embedding.num_embeddings - start
        device = embedding.weight.device
        rows_in = nn.Parameter(torch.zeros(count, embedding.embedding_dim, device=device))
        rows_out = rows_in if tied else nn.Parameter(torch.zeros(count, embedding.embedding_dim, device=device))

        class Input(nn.Module):
            def __init__(self):
                super().__init__()
                self.base, self.rows = embedding, rows_in

            def forward(self, ids):
                out = self.base(ids)
                new = ids >= start
                if new.any():
                    out = out.clone()
                    out[new] = out[new] + self.rows[ids[new] - start].to(out.dtype)
                return out

            @property
            def weight(self):
                return self.base.weight

        class Output(nn.Module):
            def __init__(self):
                super().__init__()
                self.base, self.rows = head, rows_out

            def forward(self, hidden):
                logits = self.base(hidden)
                extra = hidden.to(self.rows.dtype) @ self.rows.T
                logits[..., start:] += extra.to(logits.dtype)
                return logits

            @property
            def weight(self):
                return self.base.weight

        wrap_in, wrap_out = Input(), Output()
        model.set_input_embeddings(wrap_in)
        model.set_output_embeddings(wrap_out)

        @torch.no_grad()
        def merge():
            embedding.weight[start:] += rows_in.to(embedding.weight.dtype)
            if head.weight is not embedding.weight:
                head.weight[start:] += rows_out.to(head.weight.dtype)
            model.set_input_embeddings(embedding)
            model.set_output_embeddings(head)

        params = [rows_in] if tied else [rows_in, rows_out]
        return params, merge


def blocks_of(path, tokenizer, docs, max_len, skip=0, bos=False):
    """Token blocks of max_len from the first documents of a JSONL, documents joined by EOS."""
    eos = tokenizer.eos_token_id
    start = [tokenizer.bos_token_id] if bos else []
    room = max_len - len(start)
    import numpy as np

    stream, out = [], []
    with open(path, encoding="utf-8") as f:
        for line in islice(f, skip, skip + docs):
            if not line.strip():
                continue
            code = json.loads(line).get("code")
            if not isinstance(code, str) or not code:
                continue
            stream.extend(tokenizer(code, add_special_tokens=False)["input_ids"])
            stream.append(eos)
            while len(stream) >= room:
                out.append(np.array(start + stream[:room], dtype=np.int64))
                stream = stream[room:]
    return out


def loss_of(model, batch, device):
    import torch
    import torch.nn.functional as F

    import numpy as np

    ids = torch.from_numpy(np.stack(batch)).to(device)
    logits = model(input_ids=ids).logits
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), ids[:, 1:].reshape(-1))


def evaluate(model, blocks, micro, device, autocast):
    import torch

    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for s0 in range(0, len(blocks), micro):
            with autocast():
                total += float(loss_of(model, blocks[s0 : s0 + micro], device)) * len(blocks[s0 : s0 + micro])
            n += len(blocks[s0 : s0 + micro])
    model.train()
    return total / max(n, 1)


def adapt(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import slots as S

    torch.manual_seed(a.seed)
    out = Path(a.out)
    (out / "model").mkdir(parents=True, exist_ok=True)
    dtype = getattr(torch, a.dtype)
    tokenizer = S.tokenizer_with_slots(a.model) if a.slots else AutoTokenizer.from_pretrained(a.model)
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer needs an EOS token")
    if a.bos and tokenizer.bos_token_id is None:
        raise ValueError("--bos needs a tokenizer with a BOS token")
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(a.device)
    old_rows = model.get_input_embeddings().num_embeddings
    first_new = None
    if a.slots:
        ids, spaced, marks = S.slot_ids(tokenizer), S.spaced_ids(tokenizer), S.spelling_ids(tokenizer)
        if ids is None or spaced is None or marks is None:
            raise ValueError("The reference tokens are not single tokens of this tokenizer")
        added = sorted(ids + spaced + marks)
        first_new = added[0]
        # Every row from the first new token on is trained, so they must be the last tokens.
        if added != list(range(first_new, len(tokenizer))):
            raise ValueError("The reference tokens are not the last tokens of this tokenizer")
        # Some published models keep unused rows after the last token; they are used first.
        if len(tokenizer) > old_rows:
            model.resize_token_embeddings(len(tokenizer))
    for p in model.parameters():
        p.requires_grad_(False)
    head = model.get_output_embeddings()
    tied = head.weight is model.get_input_embeddings().weight
    rows, merge_rows = ([], None)
    if a.slots:
        rows, merge_rows = NewRows.attach(model, first_new, tied)
    wrapped = add_adapters(model, a.rank, a.alpha, skip=[head])
    low_rank = [p for _, _, m in wrapped for p in (m.A, m.B)]
    if a.checkpointing:
        model.gradient_checkpointing_enable()
        # The inputs of the first block must require a gradient for checkpointing to work.
        model.get_input_embeddings().register_forward_hook(lambda m, i, o: o.requires_grad_(True))
    model.train()

    t0 = time.time()
    blocks = blocks_of(a.data, tokenizer, a.docs, a.max_len, a.skip_docs, a.bos)
    if len(blocks) <= a.eval_blocks:
        raise ValueError("Too few documents for the evaluation blocks; raise --docs")
    held, blocks = blocks[-a.eval_blocks :], blocks[: -a.eval_blocks] if a.eval_blocks else blocks
    rng = random.Random(a.seed)
    print(
        "%d training blocks of %d tokens, %d held out; %d adapters, %d low-rank parameters, %d new rows (%.1f min)"
        % (len(blocks), a.max_len, len(held), len(wrapped), sum(p.numel() for p in low_rank),
           sum(p.shape[0] for p in rows), (time.time() - t0) / 60),
        flush=True,
    )
    groups = [dict(params=low_rank, lr=a.lr)]
    if rows:
        groups.append(dict(params=rows, lr=a.rows_lr))
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)
    base_lrs = [g["lr"] for g in groups]

    def factor(step):
        if step < a.warmup:
            return (step + 1) / a.warmup
        progress = (step - a.warmup) / max(1, a.steps - a.warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    cuda = str(a.device).startswith("cuda")

    def autocast():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda and a.dtype == "bfloat16")

    order, cursor, history = [], 0, []
    log = dict(start=evaluate(model, held, a.micro_batch, a.device, autocast))
    print("held-out loss before: %.4f" % log["start"], flush=True)
    t0 = time.time()
    for step in range(a.steps):
        for g, lr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = lr * factor(step)
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(0, a.batch, a.micro_batch):
            if cursor + a.micro_batch > len(order):
                order = list(range(len(blocks)))
                rng.shuffle(order)
                cursor = 0
            batch = [blocks[i] for i in order[cursor : cursor + a.micro_batch]]
            cursor += a.micro_batch
            with autocast():
                loss = loss_of(model, batch, a.device) * (a.micro_batch / a.batch)
            loss.backward()
            total += float(loss)
        torch.nn.utils.clip_grad_norm_(low_rank + rows, 1.0)
        optimizer.step()
        if (step + 1) % 50 == 0:
            print("step %d loss %.4f (%.1f min)" % (step + 1, total, (time.time() - t0) / 60), flush=True)
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            value = evaluate(model, held, a.micro_batch, a.device, autocast)
            history.append(dict(step=step + 1, eval_loss=value, train_loss=total))
            print("step %d held-out loss %.4f" % (step + 1, value), flush=True)

    if a.checkpointing:
        model.gradient_checkpointing_disable()
    merge_adapters(wrapped)
    if merge_rows:
        merge_rows()
    model.eval()
    final = evaluate(model, held, a.micro_batch, a.device, autocast)
    model.save_pretrained(out / "model")
    tokenizer.save_pretrained(out / "model")
    report = dict(
        vars(a),
        parameters=sum(p.numel() for p in model.parameters()),
        low_rank_parameters=sum(p.numel() for p in low_rank),
        new_rows=sum(p.shape[0] for p in rows),
        tied_embeddings=bool(tied),
        training_blocks=len(blocks),
        eval_loss_before=log["start"],
        eval_loss=final,
        history=history,
        minutes=(time.time() - t0) / 60,
    )
    (out / "results").mkdir(exist_ok=True)
    (out / "results" / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("held-out loss after merging: %.4f; saved %s" % (final, out / "model"), flush=True)
    return report


def main(argv=None):
    adapt(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())

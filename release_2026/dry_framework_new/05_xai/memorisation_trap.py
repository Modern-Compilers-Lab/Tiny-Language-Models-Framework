#!/usr/bin/env python3
"""
Memorisation trap: does an unseen name that is a PREFIX of a training name get
autocompleted into that training name?  (one checkpoint)

    CUDA_VISIBLE_DEVICES=0 python3 memorisation_trap.py --pct 0.5 --seed 2345 \
        --runs-dir RUNS --data-dir DATA --out-dir RESULTS/xai/trap

Idea
    A model that ends a name by COPYING (the name's earlier occurrence in the program says
    where it stops) is unaffected by which unseen string the name is. A model that ends a
    name by MEMORISING ("is this a complete name I saw in training?") is trapped by an
    unseen string that is the beginning of a training name: it keeps typing and completes
    the training name. Section 4.2 shows the failure; this test sets the trap on purpose.

Names (per diversity, from the generator's own LCG orbits, 01_data/generate_training_snippets.py)
    ID pool    the first pct% of each length's orbit       = every name the model trained on
    OOD pool   the last 15% of each length's orbit         = never in training (pct <= 85)
    bait       OOD name of length 2..4 that is a proper prefix of >= 1 ID name
    nobait     OOD name of length 2..4 that is a prefix of NO ID name
    Length-5 names can never be baits (5 is the maximum training length).

Arms (same skeletons, renamed three ways; length-5 slots always get plain OOD names)
    bait     every length-2..4 slot gets a bait name
    nobait   every length-2..4 slot gets a nobait name where one exists (else plain OOD;
             at low diversity almost every 2-3 letter string is a prefix of some ID name)
    ood      every slot gets a plain OOD name, i.e. the paper's renaming
    In every arm no name of a program is a prefix of another one, so the context never
    contains a legitimate longer name. Each name's actual bait status is recorded and the
    summaries group by it, so the arms only decide how many probes land in each cell.

Probes (teacher-forced, like Appendix E.1)
    Every position in the TRACE (after the first #STEP) where a name ends: the input is the
    reference text up to and including the name's last letter, the correct next token is
    the delimiter that follows ('=', '?', '+', '<', '\\n', ...). Positions past 512 tokens
    see a sliding window of at least 256 tokens.
    overrun        the model's top token is a LETTER instead of the delimiter
    For every overrun the model is decoded greedily (letters only, up to --max-extra) to
    get the name it actually writes, which is checked against the ID pool.

Randomness controls
    c_letter     fraction of the 26 letters that continue the name towards an ID name:
                 the rate at which a RANDOM extra letter would look "memorised"
    c_full       fraction of all same-length completions of the name that are ID names:
                 the rate at which random typing would land on a training name
    gen_in_OOD   comparator: how often the written name is an (unseen) held-out name,
                 against its own chance rate. Plausible-string typing would hit both
                 sets at chance; memorisation hits only the ID set
    nobait arm   matched unseen names that are prefixes of nothing: any overrun there
                 cannot be a memorised completion
    --draws      independent random renamings (default 3); seeds give model replicates
    All randomness is seeded with CRC32 of (arm, draw, snippet), independent of the model,
    so every seed of a given diversity sees identical inputs.

Outputs (in --out-dir)
    trap_pct{P}_seed{S}_summary.csv    one row per (arm, draw, length, is_bait, k-cut, delimiter-cut);
                                       arm "all" pools the arms, per draw and (draw -1) overall
    trap_pct{P}_seed{S}_overruns.csv   one row per overrun: the name, what the model wrote,
                                       whether it is a training name, the chance baselines
    trap_pct{P}_seed{S}_examples.txt   readable sample of overruns ("prints the ID name")
    trap_pct{P}_seed{S}.npz            every probe (compact), for later cuts without a rerun
"""

import argparse
import json
import math
import os
import random
import sys
import time
import zlib
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "01_data"))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import generate_training_snippets as G  # noqa: E402
from tinypy_tokenizer import TinypyTokenizer  # noqa: E402
from copy_score import load_model  # noqa: E402

STEP = "\n#STEP\n"
LETTERS = "abcdefghijklmnopqrstuvwxyz"
MIN_L, MAX_L = G.MIN_VAR_LENGTH, G.MAX_STRING_LENGTH   # 2, 5
ARMS = ("bait", "nobait", "ood")
WIN, HALF = 512, 256


def stable_seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) % (2 ** 31)


def name_to_int(s):
    v = 0
    for ch in s:
        v = v * 26 + (ord(ch) - 97)
    return v


# -----------------------------------------------------------------------------
# name pools, exact, from the generator's LCG
# -----------------------------------------------------------------------------
def window_ints(sampler, L):
    """Every orbit value in the sampler's window for length L (= the names, as ints)."""
    x0, a, c, m = sampler.params[L]
    lo, size = sampler.window[L]
    lanes = min(size, 4096)
    step = -(-size // lanes)
    x = np.array([G.lcg_jump(x0, a, c, m, lo + j * step) for j in range(lanes)], dtype=np.int64)
    base = np.arange(lanes, dtype=np.int64) * step
    out = []
    for t in range(step):
        ok = base + t < size
        out.append(x[ok])
        x = (a * x + c) % m
    return np.concatenate(out)


class Pools:
    def __init__(self, pct):
        frac = float(pct) / 100.0
        ids = G.NameSampler(frac, "id")
        ood = G.NameSampler(0.0, "ood")
        self.id_mask, self.ood_mask, self.ood = {}, {}, {}
        for L in range(MIN_L, MAX_L + 1):
            mk = np.zeros(26 ** L, dtype=bool)
            mk[window_ints(ids, L)] = True
            self.id_mask[L] = mk
            self.ood[L] = window_ints(ood, L)
            assert not mk[self.ood[L]].any(), f"ID and OOD overlap at length {L}"
            om = np.zeros(26 ** L, dtype=bool)
            om[self.ood[L]] = True
            self.ood_mask[L] = om
        # ext[L][x] = some ID name LONGER than L starts with x   (L = 1..4)
        self.ext = {}
        for L in range(1, MAX_L):
            e = np.zeros(26 ** L, dtype=bool)
            for L2 in range(max(L + 1, MIN_L), MAX_L + 1):
                e |= self.id_mask[L2].reshape(26 ** L, 26 ** (L2 - L)).any(1)
            self.ext[L] = e
        self.bait, self.nobait = {}, {}
        for L in range(MIN_L, MAX_L):
            flag = self.ext[L][self.ood[L]]
            self.bait[L] = self.ood[L][flag]
            self.nobait[L] = self.ood[L][~flag]

    def counts(self):
        return {L: dict(ood=len(self.ood[L]), bait=len(self.bait.get(L, [])),
                        nobait=len(self.nobait.get(L, []))) for L in range(MIN_L, MAX_L + 1)}

    def is_bait(self, name):
        L = len(name)
        return L < MAX_L and bool(self.ext[L][name_to_int(name)])

    def in_id(self, name):
        L = len(name)
        return MIN_L <= L <= MAX_L and bool(self.id_mask[L][name_to_int(name)])

    def in_ood(self, name):
        L = len(name)
        return MIN_L <= L <= MAX_L and bool(self.ood_mask[L][name_to_int(name)])

    def valid_next(self, name):
        """Letters x such that name+x is an ID name or the start of a longer one."""
        L = len(name) + 1
        if L > MAX_L:
            return ""
        base = name_to_int(name) * 26
        out = []
        for i, ch in enumerate(LETTERS):
            v = base + i
            if (L >= MIN_L and self.id_mask[L][v]) or (L < MAX_L and self.ext[L][v]):
                out.append(ch)
        return "".join(out)

    def n_extensions(self, name):
        L, x, n = len(name), name_to_int(name), 0
        for L2 in range(L + 1, MAX_L + 1):
            w = 26 ** (L2 - L)
            n += int(self.id_mask[L2][x * w:(x + 1) * w].sum())
        return n

    def extensions(self, name, limit=6):
        L, x, out = len(name), name_to_int(name), []
        for L2 in range(L + 1, MAX_L + 1):
            w = 26 ** (L2 - L)
            for j in np.flatnonzero(self.id_mask[L2][x * w:(x + 1) * w])[:limit - len(out)]:
                out.append(G.int_to_string(x * w + int(j), L2))
            if len(out) >= limit:
                break
        return out

    def chance_full(self, name, total_len, which="id"):
        """Fraction of same-length completions of `name` that are ID (or OOD) names."""
        e = total_len - len(name)
        if e <= 0 or total_len > MAX_L:
            return 0.0
        w = 26 ** e
        x = name_to_int(name)
        mk = (self.id_mask if which == "id" else self.ood_mask)[total_len]
        return float(mk[x * w:(x + 1) * w].sum()) / w


# -----------------------------------------------------------------------------
# renaming
# -----------------------------------------------------------------------------
def pick_pool(pools, arm, L):
    if L == MAX_L or arm == "ood":
        return pools.ood[L], "ood"
    if arm == "bait" and len(pools.bait[L]):
        return pools.bait[L], "bait"
    if arm == "nobait" and len(pools.nobait[L]):
        return pools.nobait[L], "nobait"
    return pools.ood[L], "ood_fallback"


def name_snippet(lens, arm, pools, rng):
    """Distinct names, none a prefix of another, none reserved. -> (names, sources) or None."""
    for _ in range(200):
        names, srcs, ok = [], [], True
        for L in lens:
            pool, src = pick_pool(pools, arm, L)
            for _ in range(64):
                nm = G.int_to_string(int(pool[rng.randrange(len(pool))]), L)
                if nm in G.RESERVED_WORDS or nm in names:
                    continue
                if any(nm.startswith(o) or o.startswith(nm) for o in names):
                    continue
                break
            else:
                ok = False
                break
            names.append(nm)
            srcs.append(src)
        if ok:
            return names, srcs
    return None


def is_letter(t):
    return len(t) == 1 and "a" <= t <= "z"


def find_probes(toks, names):
    """Name ends inside the trace. -> list of (q, name, k_trace, step, delimiter)."""
    p = toks.index(STEP)
    nameset = set(names)
    seen_trace = Counter()
    out, bad, i, step = [], 0, 0, 0
    n = len(toks)
    while i < n:
        t = toks[i]
        if t == STEP:
            step += 1 if i > p else 0
            i += 1
            continue
        if is_letter(t):
            j = i
            while j < n and is_letter(toks[j]):
                j += 1
            nm = "".join(toks[i:j])
            if nm not in nameset:
                bad += 1
            elif i > p and j < n:
                seen_trace[nm] += 1
                out.append((j - 1, nm, seen_trace[nm], step, toks[j]))
            i = j
        else:
            i += 1
    return out, bad


# -----------------------------------------------------------------------------
# model: logits at every position (same math as the training forward)
# -----------------------------------------------------------------------------
@torch.no_grad()
def forward_all(model, inp):
    """inp [B, T] (right-padded; causal, so padding never reaches real positions) -> [B, T, V]"""
    B, T = inp.shape
    x = model.token_embedding_table(inp)
    pos = torch.arange(T, device=inp.device)
    dist = -torch.abs(pos[None, :] - pos[:, None]).view(1, 1, T, T).float()
    causal = torch.triu(torch.full((T, T), float("-inf"), device=inp.device),
                        diagonal=1).view(1, 1, T, T)
    for blk in model.blocks:
        sa = blk.sa
        h = blk.ln1(x)
        q, k, v = sa.c_attn(h).split(sa.n_embd, dim=2)
        q = q.view(B, T, sa.n_head, sa.head_size).transpose(1, 2)
        k = k.view(B, T, sa.n_head, sa.head_size).transpose(1, 2)
        v = v.view(B, T, sa.n_head, sa.head_size).transpose(1, 2)
        s = (q @ k.transpose(-2, -1)) / math.sqrt(sa.head_size)
        att = F.softmax(s + sa.m * dist + causal, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, sa.n_embd)
        x = x + sa.c_proj(y)
        x = x + blk.ffwd(blk.ln2(x))
    return model.lm_head(model.ln_f(x))


def window_start(q):
    """Start of the window used for the logit at position q (>= 256 tokens of context)."""
    return 0 if q < WIN else HALF * (q // HALF - 1)


@torch.no_grad()
def probe_logits(model, seqs, flat, device, batch):
    """seqs: token-id lists. flat: list of (seq index, q).
    -> log-probs [len(flat), V] (numpy float32), row i for flat[i]"""
    jobs = {}
    for n, (si, q) in enumerate(flat):
        jobs.setdefault((si, window_start(q)), []).append((n, q))
    keys = sorted(jobs, key=lambda k: min(WIN, len(seqs[k[0]]) - k[1]))
    out = np.zeros((len(flat), model.lm_head.out_features), dtype=np.float32)
    for b0 in range(0, len(keys), batch):
        ks = keys[b0:b0 + batch]
        chunks = [seqs[si][s:s + WIN] for si, s in ks]
        T = max(len(c) for c in chunks)
        inp = torch.zeros((len(chunks), T), dtype=torch.long, device=device)
        for r, c in enumerate(chunks):
            inp[r, :len(c)] = torch.tensor(c, dtype=torch.long, device=device)
        lp = F.log_softmax(forward_all(model, inp).float(), dim=-1)
        rr, cc, nn_ = [], [], []
        for r, (si, s) in enumerate(ks):
            for n, q in jobs[(si, s)]:
                rr.append(r)
                cc.append(q - s)
                nn_.append(n)
        out[nn_] = lp[torch.tensor(rr, device=device), torch.tensor(cc, device=device)].cpu().numpy()
    return out


@torch.no_grad()
def continue_letters(model, contexts, first, letter_ids, device, batch, max_extra):
    """Greedy continuation after an overrun. contexts: token-id lists ending on the name's
    last letter; first: the letter id the model chose there.
    -> (extra letter strings, token id that ended the run or -1)"""
    seqs = [c + [f] for c, f in zip(contexts, first)]
    extra = [[f] for f in first]
    stop = [-1] * len(seqs)
    active = list(range(len(seqs)))
    for _ in range(max_extra - 1):
        if not active:
            break
        nxt = {}
        for b0 in range(0, len(active), batch):
            ids = active[b0:b0 + batch]
            chunks = [seqs[i][-WIN:] for i in ids]
            T = max(len(c) for c in chunks)
            inp = torch.zeros((len(ids), T), dtype=torch.long, device=device)
            last = torch.tensor([len(c) - 1 for c in chunks], device=device)
            for r, c in enumerate(chunks):
                inp[r, :len(c)] = torch.tensor(c, dtype=torch.long, device=device)
            lg = forward_all(model, inp)[torch.arange(len(ids), device=device), last]
            for i, t in zip(ids, lg.argmax(-1).tolist()):
                nxt[i] = t
        still = []
        for i in active:
            t = nxt[i]
            if t in letter_ids:
                seqs[i].append(t)
                extra[i].append(t)
                still.append(i)
            else:
                stop[i] = t
        active = still
    return extra, stop


# -----------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - hw), min(1.0, c + hw)


def summarise(df, keys):
    rows = []
    cuts = {"k_all": np.ones(len(df), bool), "k1": (df.k == 1).to_numpy()}
    dcuts = {"delim_all": np.ones(len(df), bool), "delim_eq": (df.delim == "=").to_numpy()}
    for kc, km in cuts.items():
        for dc, dm in dcuts.items():
            sub = df[km & dm]
            for key, g in sub.groupby(keys):
                n = len(g)
                ov = g[g.overrun]
                no = len(ov)
                lo, hi = wilson(no, n)
                r = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
                r.update({
                    "k_cut": kc, "delim_cut": dc, "n_probes": n,
                    "n_overrun": no, "overrun_rate": no / n if n else float("nan"),
                    "overrun_lo": lo, "overrun_hi": hi,
                    "p_letter_mean": g.p_letter.mean(),
                    # soft, not conditioned on failure: share of the letter mass on letters
                    # that lead towards a training name, against the uniform share c_letter
                    "mass_valid_mean": g.mass_valid.mean(), "c_letter_mean": g.c_letter.mean(),
                })
                if no:
                    k1 = int(ov.first_valid.sum())
                    k2 = int(ov.gen_in_ID.sum())
                    r.update({
                        "first_valid_rate": k1 / no, "first_valid_lo": wilson(k1, no)[0],
                        "first_valid_hi": wilson(k1, no)[1],
                        "chance_first_valid": ov.c_letter.mean(),
                        "gen_in_ID_rate": k2 / no, "gen_in_ID_lo": wilson(k2, no)[0],
                        "gen_in_ID_hi": wilson(k2, no)[1],
                        "chance_gen_in_ID": ov.c_full.mean(),
                        "gen_in_ID_x_chance": (k2 / no) / max(ov.c_full.mean(), 1e-12),
                        # comparator: unseen held-out names. A model that just types
                        # plausible strings lands here at its chance rate as well
                        "gen_in_OOD_rate": float(ov.gen_in_OOD.mean()),
                        "chance_gen_in_OOD": ov.c_full_ood.mean(),
                        "too_long_rate": float((ov.gen_len > MAX_L).mean()),
                        "mean_extra_letters": float((ov.gen_len - ov.L).mean()),
                    })
                rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pct", required=True)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--runs-dir", "--train-dir", dest="runs_dir", default="../work/runs")
    ap.add_argument("--data-dir", default="../work/data")
    ap.add_argument("--pool", default="10240", help="skeleton pool prefix")
    ap.add_argument("--start", type=int, default=5120,
                    help="first skeleton row; 5120.. is the held-out half (not used by the "
                         "eval CSVs, failure analysis or copy probes)")
    ap.add_argument("--n-snippets", type=int, default=2048)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    ap.add_argument("--max-extra", type=int, default=6,
                    help="letters decoded after an overrun (names are at most 5 long)")
    ap.add_argument("--n-examples", type=int, default=40)
    ap.add_argument("--out-dir", default="../work/results/xai/trap")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    ckpt = args.ckpt or os.path.join(args.runs_dir, f"run_stage1_pct{args.pct}_seed{args.seed}",
                                     "checkpoints", "shard023.pt")
    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"trap_pct{args.pct}_seed{args.seed}"
    summ_path = os.path.join(args.out_dir, f"{tag}_summary.csv")
    if os.path.exists(summ_path):
        print(f"exists, skipping: {summ_path}")
        return

    t00 = time.time()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    tok = TinypyTokenizer()
    letter_ids = {tok.encod_map[c] for c in LETTERS}
    letter_cols = np.array([tok.encod_map[c] for c in LETTERS])
    id2tok = {i: t for t, i in tok.encod_map.items()}

    pools = Pools(args.pct)
    print(f"pct {args.pct} seed {args.seed} | {ckpt}\n  name pools per length: {pools.counts()}",
          flush=True)

    skel_path = os.path.join(args.data_dir, f"{args.pool}_skeleton_snippets.txt")
    recs = []
    with open(skel_path) as f:
        for i, line in enumerate(f):
            if i < args.start:
                continue
            if len(recs) >= args.n_snippets:
                break
            recs.append((i, json.loads(line)))
    print(f"  {len(recs)} skeletons from row {args.start} of {skel_path}", flush=True)

    model, _ = load_model(ckpt, tok.vocab_size, device)

    all_rows, overrun_rows, npz = [], [], {}
    for arm in args.arms:
        for draw in range(args.draws):
            t0 = time.time()
            seqs, meta, src_count, n_bad, n_fail = [], [], Counter(), 0, 0
            for idx, rec in recs:
                rng = random.Random(stable_seed(arm, draw, idx))
                got = name_snippet(rec["lens"], arm, pools, rng)
                if got is None:
                    n_fail += 1
                    continue
                names, srcs = got
                src_count.update(srcs)
                toks = tok.tokenize(G.fill_slots(rec["trace"], names))
                pr, bad = find_probes(toks, names)
                n_bad += bad
                seqs.append([tok.encod_map[t] for t in toks])
                meta.append((idx, toks, pr))
            flat = [(si, q) for si, (_, _, pr) in enumerate(meta) for q, *_ in pr]
            lp = probe_logits(model, seqs, flat, device, args.batch_size)
            P = np.exp(lp)
            info = [(si, idx, q, nm, k, step, delim)
                    for si, (idx, _, pr) in enumerate(meta) for q, nm, k, step, delim in pr]
            # per unique name: valid next letters (towards an ID name), bait flag, #extensions
            cache = {}
            for nm in {x[3] for x in info}:
                vn = pools.valid_next(nm)
                cache[nm] = (vn, pools.is_bait(nm), pools.n_extensions(nm),
                             np.array([c in vn for c in LETTERS]))
            vmask = np.stack([cache[x[3]][3] for x in info]) if info else np.zeros((0, 26), bool)
            PL = P[:, letter_cols]                                  # [N, 26]
            p_let = PL.sum(1)
            p_val = (PL * vmask).sum(1)
            pred = lp.argmax(1)
            delim_col = np.array([tok.encod_map[x[6]] for x in info], dtype=np.int64)
            df = pd.DataFrame({
                "arm": arm, "draw": draw,
                "idx": [x[1] for x in info], "q": [x[2] for x in info],
                "name": [x[3] for x in info], "L": [len(x[3]) for x in info],
                "is_bait": [cache[x[3]][1] for x in info], "n_ext": [cache[x[3]][2] for x in info],
                "k": [x[4] for x in info], "step": [x[5] for x in info],
                "delim": [x[6] for x in info],
                "pred": [id2tok[int(t)] for t in pred],
                "p_delim": P[np.arange(len(info)), delim_col] if info else [],
                "p_letter": p_let, "mass_valid": np.where(p_let > 0, p_val / np.maximum(p_let, 1e-30), 0.0),
                "c_letter": vmask.sum(1) / 26.0,
                "valid_next": [cache[x[3]][0] for x in info],
                "overrun": np.isin(pred, list(letter_ids)),
            })
            over_ref = np.flatnonzero(df.overrun.to_numpy())
            over_ctx = [seqs[info[i][0]][max(0, info[i][2] - WIN + 1):info[i][2] + 1] for i in over_ref]
            over_first = [int(pred[i]) for i in over_ref]
            if over_ctx:
                extra, stop = continue_letters(model, over_ctx, over_first, letter_ids, device,
                                               args.batch_size * 4, args.max_extra)
            else:
                extra, stop = [], []
            gen_name, gen_len, first_valid, gen_in_id, c_full, stop_tok = [], [], [], [], [], []
            gen_in_ood, c_full_ood = [], []
            for ri, ex, st in zip(over_ref, extra, stop):
                nm = df.name.iat[ri]
                gen = nm + "".join(id2tok[t] for t in ex)
                gen_name.append(gen)
                gen_len.append(len(gen))
                first_valid.append(id2tok[ex[0]] in df.valid_next.iat[ri])
                gen_in_id.append(pools.in_id(gen))
                c_full.append(pools.chance_full(nm, len(gen)))
                gen_in_ood.append(pools.in_ood(gen))
                c_full_ood.append(pools.chance_full(nm, len(gen), "ood"))
                stop_tok.append(id2tok.get(st, "<max>"))
            df["gen_name"], df["gen_len"], df["first_valid"] = "", 0, False
            df["gen_in_ID"], df["c_full"], df["stop_tok"] = False, 0.0, ""
            df["gen_in_OOD"], df["c_full_ood"] = False, 0.0
            if len(over_ref):
                cols = df.columns
                df.iloc[over_ref, cols.get_loc("gen_name")] = gen_name
                df.iloc[over_ref, cols.get_loc("gen_len")] = gen_len
                df.iloc[over_ref, cols.get_loc("first_valid")] = first_valid
                df.iloc[over_ref, cols.get_loc("gen_in_ID")] = gen_in_id
                df.iloc[over_ref, cols.get_loc("c_full")] = c_full
                df.iloc[over_ref, cols.get_loc("stop_tok")] = stop_tok
                df.iloc[over_ref, cols.get_loc("gen_in_OOD")] = gen_in_ood
                df.iloc[over_ref, cols.get_loc("c_full_ood")] = c_full_ood
            df["first_valid"] = df.first_valid.astype(bool)
            df["gen_in_ID"] = df.gen_in_ID.astype(bool)
            df["gen_in_OOD"] = df.gen_in_OOD.astype(bool)
            all_rows.append(df)
            ov = df[df.overrun]
            overrun_rows.append(ov)
            key = f"{arm}_d{draw}"
            npz.update({
                f"{key}_L": df.L.to_numpy(np.int8), f"{key}_is_bait": df.is_bait.to_numpy(bool),
                f"{key}_k": df.k.to_numpy(np.int16), f"{key}_step": df.step.to_numpy(np.int16),
                f"{key}_idx": df.idx.to_numpy(np.int32), f"{key}_eq": (df.delim == "=").to_numpy(),
                f"{key}_overrun": df.overrun.to_numpy(bool),
                f"{key}_p_delim": df.p_delim.to_numpy(np.float16),
                f"{key}_p_letter": df.p_letter.to_numpy(np.float16),
                f"{key}_mass_valid": df.mass_valid.to_numpy(np.float16),
                f"{key}_c_letter": df.c_letter.to_numpy(np.float16),
                f"{key}_n_ext": df.n_ext.to_numpy(np.int32),
            })
            bait_l = df[df.L < MAX_L]
            print(f"  {arm:6s} draw {draw}: {len(seqs)} snippets ({n_fail} unnameable, "
                  f"{n_bad} unmatched runs) | slot sources {dict(src_count)} | "
                  f"{len(df)} probes, bait share (L<5) {bait_l.is_bait.mean():.3f} | "
                  f"overrun {df.overrun.mean():.4f} | overruns -> ID name "
                  f"{(ov.gen_in_ID.mean() if len(ov) else float('nan')):.3f} | "
                  f"{time.time()-t0:.0f}s", flush=True)

    full = pd.concat(all_rows, ignore_index=True)
    summ = summarise(full, ["arm", "draw", "L", "is_bait"])
    # arm="all": every arm pooled, per draw (renaming randomness) and over all draws (-1)
    per_draw = summarise(full.assign(arm="all"), ["arm", "draw", "L", "is_bait"])
    pooled = summarise(full.assign(arm="all", draw=-1), ["arm", "draw", "L", "is_bait"])
    summ = pd.concat([summ, per_draw, pooled], ignore_index=True)
    summ.insert(0, "model_seed", args.seed)
    summ.insert(0, "model_pct", args.pct)

    ovs = pd.concat(overrun_rows, ignore_index=True)
    ovs.insert(0, "model_seed", args.seed)
    ovs.insert(0, "model_pct", args.pct)
    ovs["ID_extensions"] = [" ".join(pools.extensions(n)) for n in ovs.name]
    keep = ["model_pct", "model_seed", "arm", "draw", "idx", "q", "k", "step", "name", "L",
            "is_bait", "n_ext", "ID_extensions", "delim", "pred", "p_delim", "p_letter",
            "gen_name", "gen_len", "gen_in_ID", "first_valid", "valid_next", "c_letter",
            "c_full", "gen_in_OOD", "c_full_ood", "stop_tok"]
    ovs[keep].to_csv(os.path.join(args.out_dir, f"{tag}_overruns.csv"), index=False)

    with open(os.path.join(args.out_dir, f"{tag}_examples.txt"), "w") as f:
        f.write(f"pct {args.pct} seed {args.seed}: overruns at a name end (teacher-forced)\n")
        f.write("name -> what the model wrote | training name? | training names it starts\n\n")
        for arm in args.arms:
            sub = ovs[(ovs.arm == arm) & (ovs.draw == 0)]
            f.write(f"=== arm {arm}: {len(sub)} overruns in draw 0\n")
            for _, r in sub.sort_values(["k", "idx"]).head(args.n_examples).iterrows():
                mark = "ID name" if r.gen_in_ID else "not ID"
                f.write(f"  {r['name']:>5} -> {r.gen_name:<8} [{mark:7}] k={r.k} step={r.step} "
                        f"expected {r.delim!r:6} | bait={bool(r.is_bait)} "
                        f"ID names starting with it: {r.ID_extensions or '-'}\n")
            f.write("\n")

    np.savez_compressed(os.path.join(args.out_dir, f"{tag}.npz"), **npz)
    summ.to_csv(summ_path + ".tmp", index=False)
    os.replace(summ_path + ".tmp", summ_path)

    h = summ[(summ.arm == "all") & (summ.draw == -1) & (summ.k_cut == "k1")
             & (summ.delim_cut == "delim_eq")]
    cols = ["L", "is_bait", "n_probes", "overrun_rate", "gen_in_ID_rate", "chance_gen_in_ID",
            "gen_in_OOD_rate", "chance_gen_in_OOD"]
    print("  first re-print (k=1), expected '=':")
    print(h[[c for c in cols if c in h]].to_string(index=False,
                                                   float_format=lambda x: f"{x:.4f}"))
    print(f"DONE {tag} in {time.time()-t00:.0f}s -> {summ_path}", flush=True)


if __name__ == "__main__":
    main()

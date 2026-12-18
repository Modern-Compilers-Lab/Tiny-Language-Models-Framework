#!/usr/bin/env python3
"""
Where a name is decided by the tracing model: at its first letter or at its end (one checkpoint).

    CUDA_VISIBLE_DEVICES=0 python3 name_decisions.py --pct 0.5 --seed 2345 \
        --runs-dir RUNS --data-dir DATA --out-dir RESULTS/xai/decisions

Code models trained on real code fail on renamed variables at the FIRST token of a name: there
the model chooses which variable comes next, and the names are part of the evidence for that
choice. The tracing model fails at the END of a name instead (paper, Sec. 4.2). This script
measures, teacher-forced, every decision the model makes about every name of the paired
evaluation pool (the same programs with training names, ID, and with held-out names, OOD):

  start    at the token before the name: which letter comes first, i.e. which variable is next;
  letters  each later letter of the name;
  end      at the name's last letter: the delimiter that follows ('=', '?', '$', ...) or one more
           letter (an overrun).

Names occur in three regions of a sequence:
  prompt   the program, before the first #STEP: the variable used next was drawn at random by the
           generator among the variables already defined, so its first letter is a real choice;
  trace    every #STEP re-prints the program: the variable that comes next is fixed by the same
           place of the previous step;
  state    "$name?value;...": the order of the variables is fixed by the previous step as well.

Measured
  decisions   every occurrence: right or not at the start, at each letter and at the end, the first
              wrong one, log-probabilities and margins (start: right letter minus the best other
              letter; end: the delimiter minus the best letter), the probability of the first
              letters of all candidates (the variables written before) at the start;
  lexicon     for the OOD names, from the generator's own name pools (memorisation_trap.Pools): at
              each letter whether the name so far still begins a training name, and at the end
              whether the name is a proper prefix of a training name ("bait"); an OOD name is never
              a complete training name.
On a sample of programs (--n-sample) split in halves by program, heads ranked on half A (OOD
names), every measure taken on half B:
  attention   at the start, the K heads with the most attention on the right variable's earlier
              first letters (ranked per region: prompt, and trace with state): their attention on
              the first letters of every candidate, the right variable's share among them; at the
              end, the K heads with the most attention on the delimiters after the name's earlier
              occurrences (the paper's copy score);
  exchange    two variables whose names have the same length exchange their names everywhere (the
              sequence stays a correct program and trace); at the first letter of either, with D the
              log-probability of the right first letter minus the other variable's before the
              exchange and D' the same after it: S = (D + D')/2 follows the variable, N = (D - D')/2
              follows the name;
  hidden      every earlier occurrence of the name (its letters and the delimiter after it) is made
              invisible to all later positions: what the model does at the start and at the end
              when nothing can be copied, i.e. from the string alone.

Outputs (in --out-dir)
  decisions_pct{P}_seed{S}.npz           every record
  decisions_pct{P}_seed{S}_summary.json  summaries (--summarize-only rebuilds it from the npz)
"""

import argparse
import json
import os
import random
import sys
import time
import zlib
from bisect import bisect_left
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
sys.path.insert(0, HERE)
from tinypy_tokenizer import TinypyTokenizer  # noqa: E402
from copy_score import load_model  # noqa: E402
from memorisation_trap import (  # noqa: E402
    HALF, LETTERS, MAX_L, STEP, WIN, Pools, is_letter, window_start)

VERSIONS = ("ID", "OOD")
REGIONS = ("prompt", "trace", "state")
GROUP_OF_REGION = ("prompt", "trace", "trace")      # start heads are ranked per group
FIRST_ERROR = ("none", "start", "letter", "end")
INNER = MAX_L - 1                                    # letters after the first one
SPLIT_SEED = 0


def seed_of(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) % (2 ** 31)


def mean(x):
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean()) if x.size else None


def batches(items, size):
    for b0 in range(0, len(items), size):
        yield items[b0:b0 + size]


# -----------------------------------------------------------------------------
# programs
# -----------------------------------------------------------------------------
def read_pool(path, start, end):
    with open(path, encoding="utf-8") as f:
        rows = [e for e in f.read().split("\n\n") if e.strip()]
    return rows[start:end]


def letter_runs(toks):
    """Every name occurrence: (first index, last index, string)."""
    out, i, n = [], 0, len(toks)
    while i < n:
        if is_letter(toks[i]):
            j = i
            while j < n and is_letter(toks[j]):
                j += 1
            out.append((i, j - 1, "".join(toks[i:j])))
            i = j
        else:
            i += 1
    return out


class Program:
    """One pool row under both namings (rows pair by index, same name lengths)."""

    def __init__(self, row, text_id, text_ood, tok):
        self.row, self.ok = row, False
        a, b = tok.tokenize(text_id), tok.tokenize(text_ood)
        if len(a) != len(b) or STEP not in a:
            return
        for x, y in zip(a, b):
            if is_letter(x) != is_letter(y) or (not is_letter(x) and x != y):
                return
        names, var_of, occ = {"ID": [], "OOD": []}, {}, []
        for s, e, name in letter_runs(a):
            other = "".join(b[s:e + 1])
            v = var_of.get(name)
            if v is None:
                v = var_of[name] = len(names["ID"])
                names["ID"].append(name)
                names["OOD"].append(other)
            elif names["OOD"][v] != other:
                return                                   # renaming not consistent: skip
            occ.append((s, e, v))
        if not occ or len(set(names["OOD"])) != len(names["OOD"]):
            return
        self.toks = {"ID": a, "OOD": b}
        self.ids = {"ID": [tok.encod_map[t] for t in a], "OOD": [tok.encod_map[t] for t in b]}
        self.n, self.step = len(a), a.index(STEP)
        self.names, self.occ = names, occ
        self.var_s, self.var_e = defaultdict(list), defaultdict(list)
        for s, e, v in occ:
            self.var_s[v].append(s)
            self.var_e[v].append(e)
        self.ok = True

    def region(self, s):
        if s < self.step:
            return 0
        return 2 if self.toks["ID"][s - 1] in ("$", ";") else 1

    def earlier(self, v, s):
        """(start, end) of the occurrences of variable v that start before position s."""
        k = bisect_left(self.var_s[v], s)
        return list(zip(self.var_s[v][:k], self.var_e[v][:k]))

    def candidates(self, s):
        """Variables with an occurrence before position s."""
        return [v for v in sorted(self.var_s) if self.var_s[v][0] < s]

    def exchanged(self, ver, x, y, tok):
        """Token ids of version ver with the names of variables x and y exchanged everywhere."""
        ids = list(self.ids[ver])
        nx = [tok.encod_map[c] for c in self.names[ver][x]]
        ny = [tok.encod_map[c] for c in self.names[ver][y]]
        for s, e, v in self.occ:
            if v == x:
                ids[s:e + 1] = ny
            elif v == y:
                ids[s:e + 1] = nx
        return ids


def build_records(progs, pools):
    """One record per name occurrence with a token before and after it."""
    rec = defaultdict(list)
    cand = {ver: [] for ver in VERSIONS}       # [26] mask of the candidates' first letters
    lexok = []                                 # [INNER] OOD name: letter j+1 keeps a training prefix
    valid = {}
    for pi, p in enumerate(progs):
        steps = [i for i, t in enumerate(p.toks["ID"]) if t == STEP]
        seen, count = [], defaultdict(int)
        for i, (s, e, v) in enumerate(p.occ):
            count[v] += 1
            if s >= 1 and e + 1 < p.n:
                rec["prog"].append(pi)
                rec["row"].append(p.row)
                rec["occ"].append(i)
                rec["var"].append(v)
                rec["k"].append(count[v])
                rec["n_cand"].append(len(seen))
                rec["length"].append(e - s + 1)
                rec["region"].append(p.region(s))
                rec["step"].append(bisect_left(steps, s))
                rec["delim"].append(p.ids["ID"][e + 1])
                nm_id, nm_ood = p.names["ID"][v], p.names["OOD"][v]
                rec["id_bait"].append(pools.is_bait(nm_id))
                rec["ood_bait"].append(pools.is_bait(nm_ood))
                for ver in VERSIONS:
                    m = np.zeros(26, bool)
                    for w in seen:
                        m[LETTERS.index(p.names[ver][w][0])] = True
                    cand[ver].append(m)
                lk = np.full(INNER, -1, np.int8)
                for j in range(1, len(nm_ood)):
                    key = nm_ood[:j]
                    if key not in valid:
                        valid[key] = pools.valid_next(key)
                    lk[j - 1] = nm_ood[j] in valid[key]
                lexok.append(lk)
            if v not in seen:
                seen.append(v)
    rec = {k: np.array(v) for k, v in rec.items()}
    rec["lexok"] = np.stack(lexok)
    return rec, {ver: np.stack(m) for ver, m in cand.items()}


# -----------------------------------------------------------------------------
# model
# -----------------------------------------------------------------------------
@torch.no_grad()
def forward(model, inp, hide=None, rows=None):
    """inp [B, T] right-padded (causal: padding never reaches real positions).
    hide [B, T] bool: keys invisible to every LATER query. rows: (batch index, query index)
    tensors of the positions whose attention rows are returned.
    -> log-probs [B, T, V], attention [n_rows, L, H, T] or None. Same math as the trainer."""
    B, T = inp.shape
    x = model.token_embedding_table(inp)
    pos = torch.arange(T, device=inp.device)
    dist = -torch.abs(pos[None, :] - pos[:, None]).view(1, 1, T, T).float()
    bias = torch.triu(torch.full((T, T), float("-inf"), device=inp.device), diagonal=1).view(1, 1, T, T)
    if hide is not None:
        later = pos[:, None] > pos[None, :]
        blocked = hide[:, None, :] & later[None]
        bias = bias + torch.zeros(B, T, T, device=inp.device).masked_fill(blocked, float("-inf"))[:, None]
    kept = []
    for blk in model.blocks:
        sa = blk.sa
        h = blk.ln1(x)
        q, k, v = sa.c_attn(h).split(sa.n_embd, dim=2)
        q = q.view(B, T, sa.n_head, sa.head_size).transpose(1, 2)
        k = k.view(B, T, sa.n_head, sa.head_size).transpose(1, 2)
        v = v.view(B, T, sa.n_head, sa.head_size).transpose(1, 2)
        s = (q @ k.transpose(-2, -1)) / (sa.head_size ** 0.5)
        att = F.softmax(s + sa.m * dist + bias, dim=-1)
        if rows is not None:
            kept.append(att[rows[0], :, rows[1], :])
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, sa.n_embd)
        x = x + sa.c_proj(y)
        x = x + blk.ffwd(blk.ln2(x))
    lp = F.log_softmax(model.lm_head(model.ln_f(x)).float(), dim=-1)
    return lp, (torch.stack(kept, 1) if rows is not None else None)


def padded(chunks, device):
    T = max(len(c) for c in chunks)
    inp = torch.zeros((len(chunks), T), dtype=torch.long, device=device)
    for r, c in enumerate(chunks):
        inp[r, :len(c)] = torch.tensor(c, dtype=torch.long, device=device)
    return inp


def windows(n):
    """(window start, first query, end query) covering the queries 0..n-2 exactly as
    memorisation_trap.window_start assigns them (>= 256 tokens of context past 512)."""
    out = [(0, 0, min(WIN, n - 1))]
    b = WIN // HALF
    while HALF * b < n - 1:
        out.append((HALF * (b - 1), HALF * b, min(HALF * (b + 1), n - 1)))
        b += 1
    return out


@torch.no_grad()
def position_stats(model, seqs, letter_cols, device, batch):
    """Teacher-forced statistics of every next-token decision of every sequence.
    -> per sequence: lp [n-1] log-probability of the actual next token, arg [n-1] top token,
       let [n-1, 26] log-probabilities of the 26 letters."""
    jobs = [(si, ws, q0, q1) for si, s in enumerate(seqs) for ws, q0, q1 in windows(len(s))]
    jobs.sort(key=lambda j: min(WIN, len(seqs[j[0]]) - j[1]))
    out = [dict(lp=np.zeros(len(s) - 1, np.float32), arg=np.zeros(len(s) - 1, np.int16),
                let=np.zeros((len(s) - 1, 26), np.float32)) for s in seqs]
    cols = torch.tensor(letter_cols, device=device)
    for chunk in batches(jobs, batch):
        lp, _ = forward(model, padded([seqs[si][ws:ws + WIN] for si, ws, _, _ in chunk], device))
        for r, (si, ws, q0, q1) in enumerate(chunk):
            rows = lp[r, q0 - ws:q1 - ws]
            tgt = torch.tensor(seqs[si][q0 + 1:q1 + 1], device=device)
            o = out[si]
            o["lp"][q0:q1] = rows.gather(1, tgt[:, None])[:, 0].cpu().numpy()
            o["arg"][q0:q1] = rows.argmax(1).cpu().numpy()
            o["let"][q0:q1] = rows[:, cols].cpu().numpy()
    return out


# -----------------------------------------------------------------------------
# 1. every decision
# -----------------------------------------------------------------------------
def decisions(progs, rec, stats, cand_mask, ver, letter_index):
    n = len(rec["prog"])
    out = dict(start_right=np.zeros(n, bool), start_lp=np.zeros(n, np.float32),
               start_margin=np.zeros(n, np.float32), cand_mass=np.zeros(n, np.float32),
               letters=np.full((n, INNER), -1, np.int8), early_stop=np.zeros(n, bool),
               end_right=np.zeros(n, bool), end_lp=np.zeros(n, np.float32),
               end_margin=np.zeros(n, np.float32), end_p_letter=np.zeros(n, np.float32),
               overrun=np.zeros(n, bool))
    order = np.argsort(rec["prog"], kind="stable")
    bounds = np.searchsorted(rec["prog"][order], np.arange(len(progs) + 1))
    for pi, p in enumerate(progs):
        idx = order[bounds[pi]:bounds[pi + 1]]
        if not len(idx):
            continue
        st, ids, m = stats[pi], np.array(p.ids[ver]), len(idx)
        S = np.array([p.occ[i][0] for i in rec["occ"][idx]])
        E = np.array([p.occ[i][1] for i in rec["occ"][idx]])
        q = S - 1
        let = st["let"][q]
        out["start_right"][idx] = st["arg"][q] == ids[S]
        out["start_lp"][idx] = st["lp"][q]
        other = let.copy()
        other[np.arange(m), letter_index[ids[S]]] = -np.inf
        out["start_margin"][idx] = st["lp"][q] - other.max(1)
        out["cand_mass"][idx] = (np.exp(let) * cand_mask[idx]).sum(1)
        early = np.zeros(m, bool)
        for j in range(1, MAX_L):
            has = S + j <= E
            if not has.any():
                break
            qj = np.where(has, S + j - 1, 0)
            right = st["arg"][qj] == ids[np.where(has, S + j, 0)]
            out["letters"][idx[has], j - 1] = right[has]
            early |= has & ~right & (letter_index[st["arg"][qj]] < 0)
        out["early_stop"][idx] = early
        le = st["let"][E]
        out["end_right"][idx] = st["arg"][E] == ids[E + 1]
        out["end_lp"][idx] = st["lp"][E]
        out["end_margin"][idx] = st["lp"][E] - le.max(1)
        out["end_p_letter"][idx] = np.exp(le).sum(1)
        out["overrun"][idx] = letter_index[st["arg"][E]] >= 0
    wrong_letter = (out["letters"] == 0).any(1)
    out["first_error"] = np.where(~out["start_right"], 1, np.where(
        wrong_letter, 2, np.where(~out["end_right"], 3, 0))).astype(np.int8)
    return out


# -----------------------------------------------------------------------------
# 2. attention at the start and at the end
# -----------------------------------------------------------------------------
def row_batches(keys, size_of, max_rows, max_windows=32):
    cur, rows = [], 0
    for k in keys:
        r = size_of(k)
        if cur and (rows + r > max_rows or len(cur) >= max_windows):
            yield cur
            cur, rows = [], 0
        cur.append(k)
        rows += r
    if cur:
        yield cur


@torch.no_grad()
def attention_pass(model, progs, rec, occs, ver, device, max_rows, heads=None):
    """Attention at the start (query s-1) and at the end (query e) of the occurrences `occs`
    (record indices), in the window of the end query.
    -> gold_start [n, L, H] on the first letters of the variable's earlier occurrences,
       gold_end [n, L, H] on the delimiters after them; with heads ({group: [(l, h), ...]}),
       per occurrence the mean over its group's heads of the attention on each candidate's
       earlier first letters (candidates in variable order) and the right variable's index."""
    L, H = model.n_layer, model.n_head
    n = len(occs)
    gold_start = np.zeros((n, L, H), np.float32)
    gold_end = np.zeros((n, L, H), np.float32)
    cand, slot = [np.zeros(0, np.float32)] * n, np.full(n, -1)
    union = sorted({lh for hs in (heads or {}).values() for lh in hs})
    where = {lh: i for i, lh in enumerate(union)}
    groups = defaultdict(list)
    for j, o in enumerate(occs):
        p = progs[rec["prog"][o]]
        groups[(int(rec["prog"][o]), window_start(p.occ[rec["occ"][o]][1]))].append(j)
    for keys in row_batches(sorted(groups), lambda k: 2 * len(groups[k]), max_rows):
        chunks = [progs[pi].ids[ver][ws:ws + WIN] for pi, ws in keys]
        inp = padded(chunks, device)
        T = inp.shape[1]
        b_idx, q_idx, wg, info, crow = [], [], [], [], []
        for r, (pi, ws) in enumerate(keys):
            p = progs[pi]
            for j in groups[(pi, ws)]:
                o = occs[j]
                s, e, v = p.occ[rec["occ"][o]]
                early = [(s2, e2) for s2, e2 in p.earlier(v, s) if s2 >= ws]
                w0, w1 = np.zeros(T, np.float32), np.zeros(T, np.float32)
                for s2, e2 in early:
                    w0[s2 - ws] = 1
                    w1[e2 + 1 - ws] = 1
                b_idx += [r, r]
                q_idx += [s - 1 - ws, e - ws]
                wg += [w0, w1]
                info += [(j, 0), (j, 1)]
                if heads is not None:
                    cs = p.candidates(s)
                    wc = np.zeros((len(cs), T), np.float32)
                    for ci, c in enumerate(cs):
                        for x in p.var_s[c]:
                            if x >= s:
                                break
                            if x >= ws:
                                wc[ci, x - ws] = 1
                    group = GROUP_OF_REGION[rec["region"][o]]
                    crow.append((len(b_idx) - 2, j, cs.index(v), wc, group))
        rows = (torch.tensor(b_idx, device=device), torch.tensor(q_idx, device=device))
        _, att = forward(model, inp, rows=rows)                       # [R, L, H, T]
        g = torch.einsum("rlht,rt->rlh", att, torch.tensor(np.stack(wg), device=device)).cpu().numpy()
        for (j, kind), val in zip(info, g):
            (gold_start if kind == 0 else gold_end)[j] = val
        if heads is not None and crow:
            sel = att[torch.tensor([c[0] for c in crow], device=device)]
            sel = sel[:, torch.tensor([l for l, _ in union], device=device),
                      torch.tensor([h for _, h in union], device=device)]   # [Rs, U, T]
            vmax = max(c[3].shape[0] for c in crow)
            wc = np.zeros((len(crow), vmax, T), np.float32)
            for i, c in enumerate(crow):
                wc[i, :c[3].shape[0]] = c[3]
            mass = torch.einsum("rut,rvt->ruv", sel, torch.tensor(wc, device=device)).cpu().numpy()
            for i, (_, j, sl, w, group) in enumerate(crow):
                hs = [where[lh] for lh in heads[group]]
                cand[j] = mass[i, hs, :w.shape[0]].mean(0)
                slot[j] = sl
    return gold_start, gold_end, cand, slot


# -----------------------------------------------------------------------------
# 3. exchange two names of the same length
# -----------------------------------------------------------------------------
def exchange_pass(model, progs, rec, prog_list, stats, letter_cols, tok, device, batch):
    pairs = {}
    for pi in prog_list:
        p = progs[pi]
        nv = len(p.names["ID"])
        ok = [(x, y) for x in range(nv) for y in range(x + 1, nv)
              if len(p.names["ID"][x]) == len(p.names["ID"][y])
              and all(p.names[ver][x][0] != p.names[ver][y][0] for ver in VERSIONS)]
        random.Random(seed_of("exchange", p.row)).shuffle(ok)
        pairs[pi] = ok[:2]
    by_prog = defaultdict(list)
    for o in range(len(rec["prog"])):
        by_prog[int(rec["prog"][o])].append(o)
    out = {}
    for ver in VERSIONS:
        meta = [(pi, x, y) for pi in prog_list for x, y in pairs[pi]]
        if not meta:
            continue
        alt = position_stats(model, [progs[pi].exchanged(ver, x, y, tok) for pi, x, y in meta],
                             letter_cols, device, batch)
        res = defaultdict(list)
        for (pi, x, y), sa in zip(meta, alt):
            p, sb = progs[pi], stats[ver][pi]
            for o in by_prog[pi]:
                s, e, v = p.occ[rec["occ"][o]]
                if v not in (x, y):
                    continue
                w = y if v == x else x
                if p.var_s[w][0] >= s:
                    continue                                   # the other one is not written yet
                own, oth = LETTERS.index(p.names[ver][v][0]), LETTERS.index(p.names[ver][w][0])
                q = s - 1
                res["rec"].append(o)
                res["D"].append(sb["let"][q, own] - sb["let"][q, oth])
                res["D_alt"].append(sa["let"][q, oth] - sa["let"][q, own])
                res["right"].append(sb["arg"][q] == p.ids[ver][s])
                res["right_alt"].append(sa["arg"][q] == tok.encod_map[p.names[ver][w][0]])
        for k, v in res.items():
            out[f"{ver}.{k}"] = np.array(v)
        print(f"  exchange {ver}: {len(res['rec'])} decisions", flush=True)
    return out


# -----------------------------------------------------------------------------
# 4. earlier occurrences hidden
# -----------------------------------------------------------------------------
@torch.no_grad()
def hidden_pass(model, progs, rec, occs, ver, letter_index, letter_cols, device, batch):
    n = len(occs)
    out = dict(start_right=np.zeros(n, bool), start_lp=np.zeros(n, np.float32),
               start_margin=np.zeros(n, np.float32), end_right=np.zeros(n, bool),
               end_lp=np.zeros(n, np.float32), end_margin=np.zeros(n, np.float32),
               end_p_letter=np.zeros(n, np.float32), overrun=np.zeros(n, bool))
    cols = torch.tensor(letter_cols, device=device)
    li = torch.tensor(letter_index, device=device)
    for chunk in batches(list(range(n)), batch):
        seqs, hides, qs, qe, ts, te = [], [], [], [], [], []
        for j in chunk:
            o = occs[j]
            p = progs[rec["prog"][o]]
            s, e, v = p.occ[rec["occ"][o]]
            ws = window_start(e)
            c = p.ids[ver][ws:ws + WIN]
            h = np.zeros(len(c), bool)
            for s2, e2 in p.earlier(v, s):
                lo, hi = max(s2, ws), min(e2 + 2, ws + len(c))
                if lo < hi:
                    h[lo - ws:hi - ws] = True
            seqs.append(c)
            hides.append(h)
            qs.append(s - 1 - ws)
            qe.append(e - ws)
            ts.append(p.ids[ver][s])
            te.append(p.ids[ver][e + 1])
        inp = padded(seqs, device)
        hide = torch.zeros(inp.shape, dtype=torch.bool, device=device)
        for r, h in enumerate(hides):
            hide[r, :len(h)] = torch.from_numpy(h).to(device)
        lp, _ = forward(model, inp, hide=hide)
        r = torch.arange(len(chunk), device=device)
        st, en = lp[r, torch.tensor(qs, device=device)], lp[r, torch.tensor(qe, device=device)]
        ts, te = torch.tensor(ts, device=device), torch.tensor(te, device=device)
        own = st.gather(1, ts[:, None])[:, 0]
        other = st[:, cols].clone()
        other[r, li[ts]] = float("-inf")
        idx = np.array(chunk)
        out["start_right"][idx] = (st.argmax(1) == ts).cpu().numpy()
        out["start_lp"][idx] = own.cpu().numpy()
        out["start_margin"][idx] = (own - other.max(1).values).cpu().numpy()
        end = en.gather(1, te[:, None])[:, 0]
        out["end_right"][idx] = (en.argmax(1) == te).cpu().numpy()
        out["end_lp"][idx] = end.cpu().numpy()
        out["end_margin"][idx] = (end - en[:, cols].max(1).values).cpu().numpy()
        out["end_p_letter"][idx] = en[:, cols].exp().sum(1).cpu().numpy()
        out["overrun"][idx] = (li[en.argmax(1)] >= 0).cpu().numpy()
    return out


# -----------------------------------------------------------------------------
def sample_per_program(rec, progs_in, mask, per_program, tag):
    """Up to per_program records per (program, region group), seeded by the program row."""
    chosen = []
    by = defaultdict(list)
    for o in np.flatnonzero(mask):
        by[(int(rec["prog"][o]), GROUP_OF_REGION[rec["region"][o]])].append(int(o))
    for (pi, group), os_ in sorted(by.items()):
        if pi not in progs_in:
            continue
        rng = random.Random(seed_of(tag, rec["row"][os_[0]], group))
        chosen += sorted(rng.sample(os_, min(per_program, len(os_))))
    return np.array(sorted(chosen), dtype=int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pct", required=True)
    ap.add_argument("--seed", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--runs-dir", default="../work/runs")
    ap.add_argument("--data-dir", default="../work/data")
    ap.add_argument("--pool", type=int, default=10240)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=2048)
    ap.add_argument("--n-sample", type=int, default=1000,
                    help="programs (from --start) for the attention, exchange and hidden passes")
    ap.add_argument("--att-per-program", type=int, default=24,
                    help="occurrences per program and region group in the attention pass")
    ap.add_argument("--hidden-per-program", type=int, default=8)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--max-rows", type=int, default=768)
    ap.add_argument("--out-dir", default="../work/results/xai/decisions")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()

    tag = f"decisions_pct{a.pct}_seed{a.seed}"
    npz_path = os.path.join(a.out_dir, tag + ".npz")
    if a.summarize_only:
        write_summary(np.load(npz_path, allow_pickle=False), a.out_dir, tag)
        return
    ckpt = a.ckpt or os.path.join(a.runs_dir, f"run_stage1_pct{a.pct}_seed{a.seed}", "checkpoints", "shard023.pt")
    os.makedirs(a.out_dir, exist_ok=True)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(a.device)
    tok = TinypyTokenizer()
    model, _ = load_model(ckpt, tok.vocab_size, device)
    H = model.n_head
    letter_cols = [tok.encod_map[c] for c in LETTERS]
    letter_index = np.full(tok.vocab_size, -1, np.int64)
    letter_index[letter_cols] = np.arange(26)
    pools = Pools(a.pct)
    t0 = time.time()
    print(f"pct {a.pct} seed {a.seed} | {ckpt}", flush=True)

    rows_id = read_pool(os.path.join(a.data_dir, f"{a.pool}_{a.pct}_snippets_test_ID.txt"), a.start, a.end)
    rows_ood = read_pool(os.path.join(a.data_dir, f"{a.pool}_snippets_test_OOD.txt"), a.start, a.end)
    progs = [Program(a.start + i, x, y, tok) for i, (x, y) in enumerate(zip(rows_id, rows_ood))]
    skipped = sum(not p.ok for p in progs)
    progs = [p for p in progs if p.ok]
    rec, cand_mask = build_records(progs, pools)
    n_occ = len(rec["prog"])
    print(f"{len(progs)} programs ({skipped} skipped: not aligned), {n_occ} name occurrences: "
          + ", ".join(f"{r} {int((rec['region'] == i).sum())}" for i, r in enumerate(REGIONS)), flush=True)

    # ---- 1. every decision ---------------------------------------------------------------
    stats, res = {}, {}
    for ver in VERSIONS:
        stats[ver] = position_stats(model, [p.ids[ver] for p in progs], letter_cols, device, a.batch)
        res[ver] = decisions(progs, rec, stats[ver], cand_mask[ver], ver, letter_index)
        fe = res[ver]["first_error"][rec["region"] >= 1]
        print(f"  {ver} trace: names right {(fe == 0).mean():.4f}; first error start "
              f"{(fe == 1).mean():.4f}, letter {(fe == 2).mean():.4f}, end {(fe == 3).mean():.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    # ---- halves of the sample ----------------------------------------------------------------
    n_s = min(a.n_sample, len(progs))
    perm = np.random.default_rng(SPLIT_SEED).permutation(n_s)
    half_a, half_b = set(perm[: n_s // 2].tolist()), set(perm[n_s // 2:].tolist())
    usable = rec["k"] >= 2
    occ_a = sample_per_program(rec, half_a, usable, a.att_per_program, "att")
    occ_b = sample_per_program(rec, half_b, usable, a.att_per_program, "att")

    # ---- 2. attention ------------------------------------------------------------------------
    gs, ge, _, _ = attention_pass(model, progs, rec, occ_a, "OOD", device, a.max_rows)
    heads, ranks = {}, {}
    in_group = {g: np.array([GROUP_OF_REGION[r] == g for r in rec["region"][occ_a]]) for g in ("prompt", "trace")}
    for name, gold, group in (("prompt", gs, "prompt"), ("trace", gs, "trace"), ("end", ge, "trace")):
        score = gold[in_group[group]].mean(0)
        order = np.argsort(-score, axis=None)[:a.k]
        heads[name] = [divmod(int(i), H) for i in order]
        ranks[name] = [float(score.flat[i]) for i in order]
    print("heads " + "; ".join(f"{g}: " + ", ".join(f"L{l}H{h} {s:.3f}" for (l, h), s in zip(heads[g], ranks[g]))
                               for g in heads) + f" ({time.time() - t0:.0f}s)", flush=True)
    att = {ver: attention_pass(model, progs, rec, occ_b, ver, device, a.max_rows,
                               heads={g: heads[g] for g in ("prompt", "trace")}) for ver in VERSIONS}
    print(f"  attention on {len(occ_b)} occurrences ({time.time() - t0:.0f}s)", flush=True)

    # ---- 3. exchange ---------------------------------------------------------------------------
    exch = exchange_pass(model, progs, rec, sorted(half_b), stats, letter_cols, tok, device, a.batch)
    del stats

    # ---- 4. hidden -------------------------------------------------------------------------------
    occ_h = sample_per_program(rec, half_b, usable, a.hidden_per_program, "hidden")
    hid = {ver: hidden_pass(model, progs, rec, occ_h, ver, letter_index, letter_cols, device, a.batch)
           for ver in VERSIONS}
    print(f"  hidden on {len(occ_h)} occurrences ({time.time() - t0:.0f}s)", flush=True)

    # ---- save --------------------------------------------------------------------------------------
    z = {f"rec.{k}": v for k, v in rec.items()}
    for ver in VERSIONS:
        for k, v in res[ver].items():
            z[f"{ver}.{k}"] = v
        g0, g1, cand, slot = att[ver]
        z[f"att.{ver}.gold_start"] = g0.astype(np.float16)
        z[f"att.{ver}.gold_end"] = g1.astype(np.float16)
        z[f"att.{ver}.cand_n"] = np.array([len(c) for c in cand])
        z[f"att.{ver}.cand"] = np.concatenate(cand).astype(np.float32)
        z[f"att.{ver}.slot"] = slot
        for k, v in hid[ver].items():
            z[f"hid.{ver}.{k}"] = v
    for k, v in exch.items():
        z[f"exch.{k}"] = v
    z["att.occ"], z["hid.occ"] = occ_b, occ_h
    for g in heads:
        z[f"heads.{g}"] = np.array(heads[g])
        z[f"heads.{g}.score"] = np.array(ranks[g])
    meta = dict(pct=a.pct, seed=a.seed, ckpt=ckpt, programs=len(progs), skipped=skipped,
                rows=[a.start, a.end], n_sample=n_s, k=a.k, minutes=(time.time() - t0) / 60)
    z["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(npz_path, **z)
    write_summary(np.load(npz_path, allow_pickle=False), a.out_dir, tag)
    print(f"DONE {tag} ({(time.time() - t0) / 60:.1f} min)", flush=True)


# -----------------------------------------------------------------------------
# summaries
# -----------------------------------------------------------------------------
def write_summary(z, out_dir, tag):
    s = summarize(z)
    with open(os.path.join(out_dir, tag + "_summary.json"), "w") as f:
        json.dump(s, f, indent=1)
    print(json.dumps(s["headline"], indent=1), flush=True)


def summarize(z):
    rec = {k[4:]: z[k] for k in z.files if k.startswith("rec.")}
    region, k, length = rec["region"], rec["k"], rec["length"]
    groups = {"prompt": (region == 0) & (k >= 2), "prompt_new": (region == 0) & (k == 1),
              "trace": region == 1, "state": region == 2, "trace_all": region >= 1}
    out = dict(meta=json.loads(str(z["meta"])),
               heads={g: [f"L{l}H{h}" for l, h in z[f"heads.{g}"]] for g in ("prompt", "trace", "end")},
               head_scores={g: z[f"heads.{g}.score"].tolist() for g in ("prompt", "trace", "end")})
    for ver in VERSIONS:
        def g(name):
            return z[f"{ver}.{name}"]
        fe, letters = g("first_error"), g("letters")
        d = {}
        for gname, m in groups.items():
            if not m.any():
                continue
            f, lt = fe[m], letters[m]
            wrong = f > 0
            e = dict(n=int(m.sum()), names_right=mean(f == 0), start_right=mean(g("start_right")[m]),
                     letters_right=mean(lt[lt >= 0] == 1), end_right=mean(g("end_right")[m]),
                     p_start=mean(np.exp(g("start_lp")[m])), cand_mass=mean(g("cand_mass")[m]),
                     start_margin=mean(g("start_margin")[m]), p_stop=mean(np.exp(g("end_lp")[m])),
                     end_p_letter=mean(g("end_p_letter")[m]), end_margin=mean(g("end_margin")[m]),
                     wrong=int(wrong.sum()),
                     first_error={FIRST_ERROR[c]: mean(f[wrong] == c) for c in (1, 2, 3)} if wrong.any() else None,
                     end_errors_overrun=mean(g("overrun")[m & (fe == 3)]) if (m & (fe == 3)).any() else None,
                     early_stop=mean(g("early_stop")[m]), by_length={})
            for n_ in range(2, MAX_L + 1):
                mm = m & (length == n_)
                if not mm.any():
                    continue
                ff, ll = fe[mm], letters[mm]
                e["by_length"][n_] = dict(
                    n=int(mm.sum()), names_right=mean(ff == 0), start_right=mean(g("start_right")[mm]),
                    letters_right=mean(ll[ll >= 0] == 1), end_right=mean(g("end_right")[mm]),
                    p_stop=mean(np.exp(g("end_lp")[mm])), overrun=mean(g("overrun")[mm]),
                    first_error={FIRST_ERROR[c]: mean(ff[ff > 0] == c) for c in (1, 2, 3)} if (ff > 0).any() else None)
            if ver == "OOD":
                for flag, nm in ((True, "bait"), (False, "nobait")):
                    mm = m & (rec["ood_bait"] == flag) & (length < MAX_L)
                    e[nm] = dict(n=int(mm.sum()), end_right=mean(g("end_right")[mm]),
                                 p_stop=mean(np.exp(g("end_lp")[mm])), overrun=mean(g("overrun")[mm]))
                lk = rec["lexok"][m]
                e["letters_by_lexicon"] = {
                    "consistent": dict(n=int((lk == 1).sum()), right=mean(lt[lk == 1] == 1)),
                    "conflict": dict(n=int((lk == 0).sum()), right=mean(lt[lk == 0] == 1))}
            else:
                for flag, nm in ((True, "prefix_of_longer"), (False, "not_prefix")):
                    mm = m & (rec["id_bait"] == flag) & (length < MAX_L)
                    e[nm] = dict(n=int(mm.sum()), end_right=mean(g("end_right")[mm]),
                                 p_stop=mean(np.exp(g("end_lp")[mm])))
            d[gname] = e

        # attention (half B)
        occ = z["att.occ"]
        reg = region[occ]
        n_c, cand, slot = z[f"att.{ver}.cand_n"], z[f"att.{ver}.cand"], z[f"att.{ver}.slot"]
        offs = np.concatenate([[0], np.cumsum(n_c)[:-1]]).astype(int)
        g0 = z[f"att.{ver}.gold_start"].astype(np.float32)
        g1 = z[f"att.{ver}.gold_end"].astype(np.float32)
        d["attention"] = {}
        for group in ("prompt", "trace"):
            sel = np.flatnonzero(np.array([GROUP_OF_REGION[r] == group for r in reg], dtype=bool))
            share, best, uni, total = [], [], [], []
            for j in sel:
                mass = cand[offs[j]:offs[j] + n_c[j]]
                total.append(mass.sum())
                if n_c[j] < 2 or mass.sum() <= 0:
                    continue
                sh = mass / mass.sum()
                share.append(sh[slot[j]])
                best.append(np.delete(sh, slot[j]).max())
                uni.append(1.0 / n_c[j])
            hs = [tuple(h) for h in z[f"heads.{group}"]]
            he = [tuple(h) for h in z["heads.end"]]
            d["attention"][group] = dict(
                n=int(len(sel)), with_two_or_more=len(share), on_candidates=mean(total),
                right_share=mean(share), best_other_share=mean(best), uniform=mean(uni),
                right_share_median=float(np.median(share)) if share else None,
                start_top_head=mean(g0[sel, hs[0][0], hs[0][1]]) if len(sel) else None,
                start_heads=mean(np.mean([g0[sel, l, h] for l, h in hs], 0)) if len(sel) else None,
                end_top_head=mean(g1[sel, he[0][0], he[0][1]]) if len(sel) else None,
                end_heads=mean(np.mean([g1[sel, l, h] for l, h in he], 0)) if len(sel) else None)

        # exchange (half B)
        if f"exch.{ver}.rec" in z.files:
            ro = z[f"exch.{ver}.rec"]
            D, Da = z[f"exch.{ver}.D"], z[f"exch.{ver}.D_alt"]
            S, N = (D + Da) / 2, (D - Da) / 2
            d["exchange"] = {}
            for gname, rg in (("prompt", region[ro] == 0), ("trace", region[ro] == 1), ("state", region[ro] == 2)):
                if not rg.any():
                    continue
                d["exchange"][gname] = dict(
                    n=int(rg.sum()), S=mean(S[rg]), N=mean(N[rg]), N_abs=mean(np.abs(N[rg])),
                    S_positive=mean(S[rg] > 0), right=mean(z[f"exch.{ver}.right"][rg]),
                    right_after=mean(z[f"exch.{ver}.right_alt"][rg]))

        # hidden (half B)
        ho = z["hid.occ"]
        d["hidden"] = {}
        for gname, rg in (("prompt", region[ho] == 0), ("trace_all", region[ho] >= 1)):
            if not rg.any():
                continue
            o = ho[rg]

            def hv(name):
                return z[f"hid.{ver}.{name}"][rg]
            e = dict(n=int(rg.sum()), start_right=mean(hv("start_right")),
                     start_right_full=mean(g("start_right")[o]), end_right=mean(hv("end_right")),
                     end_right_full=mean(g("end_right")[o]), p_stop=mean(np.exp(hv("end_lp"))),
                     p_stop_full=mean(np.exp(g("end_lp")[o])), overrun=mean(hv("overrun")),
                     end_margin=mean(hv("end_margin")), end_margin_full=mean(g("end_margin")[o]),
                     by_length={})
            ln = length[o]
            for n_ in range(2, MAX_L + 1):
                mm = ln == n_
                if mm.any():
                    e["by_length"][n_] = dict(n=int(mm.sum()), end_right=mean(hv("end_right")[mm]),
                                              end_right_full=mean(g("end_right")[o][mm]),
                                              p_stop=mean(np.exp(hv("end_lp")[mm])),
                                              overrun=mean(hv("overrun")[mm]))
            bait = rec["ood_bait"][o] if ver == "OOD" else rec["id_bait"][o]
            for flag, nm in ((True, "prefix_of_training_name"), (False, "not_prefix")):
                mm = (bait == flag) & (ln < MAX_L)
                e[nm] = dict(n=int(mm.sum()), end_right=mean(hv("end_right")[mm]),
                             end_right_full=mean(g("end_right")[o][mm]), overrun=mean(hv("overrun")[mm]))
            d["hidden"][gname] = e
        out[ver] = d

    out["headline"] = {ver: dict(
        trace_names_right=out[ver]["trace_all"]["names_right"],
        trace_first_error=out[ver]["trace_all"]["first_error"],
        trace_start_right=out[ver]["trace_all"]["start_right"],
        trace_end_right=out[ver]["trace_all"]["end_right"],
        prompt_start_right=out[ver].get("prompt", {}).get("start_right"),
        start_share=dict((g, out[ver]["attention"][g]["right_share"]) for g in ("prompt", "trace")),
        exchange_N=dict((g, v["N"]) for g, v in out[ver].get("exchange", {}).items()),
        exchange_S=dict((g, v["S"]) for g, v in out[ver].get("exchange", {}).items()),
        hidden_end_right=out[ver]["hidden"].get("trace_all", {}).get("end_right"),
        hidden_start_right=out[ver]["hidden"].get("trace_all", {}).get("start_right"))
        for ver in VERSIONS}
    return out


if __name__ == "__main__":
    main()

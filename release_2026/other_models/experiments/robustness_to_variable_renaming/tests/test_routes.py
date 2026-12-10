"""Tests of the routes experiment: the exchanged pair, the even spread of attention, the
decomposition on planted scores, and a complete run on small models."""

import json
import random

import numpy as np
import pytest

from test_pointer import run_experiment, small_checkpoint


def test_swap_mapping_exchanges_two_names_and_records_them():
    from routes import swap_mapping

    store = {}
    rec = dict(src="s", names=["path", "mode", "handle", "line"])
    for seed in range(10):
        mapping = swap_mapping(rec, random.Random(seed), store)
        a, b = store["s"]
        assert mapping == {a: b, b: a} and a != b and {a, b} <= set(rec["names"])
    assert swap_mapping(dict(src="t", names=["only"]), random.Random(0), store) == {}
    assert store["t"] is None


def test_partner_is_the_other_variable_of_the_pair_when_written_before():
    from routes import partner_of

    keys = ["path", "mode", "handle"]
    assert partner_of(keys, 2, ("handle", "path")) == 0
    assert partner_of(keys, 0, ("handle", "path")) == 2
    assert partner_of(keys, 1, ("handle", "path")) == -1
    assert partner_of(keys, 2, ("handle", "line")) == -1  # "line" was not written before
    assert partner_of(keys, 2, None) == -1


def test_uniform_rows_give_every_candidate_the_same_weight():
    import torch

    from routes import uniform_rows

    queries = [dict(cands=[dict(first=[1, 4]), dict(first=[2])]), dict(cands=[dict(first=[0, 1, 3])])]
    rows = uniform_rows((2, 6), queries, "cpu")
    assert torch.allclose(rows.sum(1), torch.ones(2))
    assert rows[0, 1] == rows[0, 4] == 0.25 and rows[0, 2] == 0.5
    assert torch.allclose(rows[1, [0, 1, 3]], torch.full((3,), 1 / 3))


def planted(seed=0, items=400):
    """Items whose raw scores are a structure term plus a name term, under the original names,
    unseen names, one exchanged pair, the same pair with random strings (and exchanged), with
    every variable hidden and with the pair hidden. Each pass divides its raw scores by its own
    normalisation scale and adds a constant offset per token, as a final layer norm does."""
    rng = np.random.default_rng(seed)
    views = ("identity", "samelen", "familiar", "pair1", "rand1", "randx1", "rerand1", "rerandx1")
    z = {"views": np.array(views), "ks": np.array([1], dtype=np.int16)}
    store = {v: {} for v in views}
    offset = rng.normal(0, 1, 100000)

    def push(view, key, value):
        store[view].setdefault(key, []).append(value)

    truth = []
    for i in range(items):
        k = int(rng.integers(2, 6))
        s = rng.normal(0, 2, k)
        m = rng.normal(0, 2, k)  # m[c]: fit of the original name of candidate c here
        r = rng.normal(0, 1, k)  # the fit of each candidate's random string
        r2 = rng.normal(0, 1, k)  # the same for a second set of random strings
        toks = np.arange(10 * i, 10 * i + k)
        gold = int(rng.integers(k))
        other = int((gold + 1 + rng.integers(k - 1)) % k)
        in_pair = rng.random() < 0.7
        partner = other if in_pair else -1
        ident_tok = toks
        for view in views:
            names = np.arange(k)
            if view in ("pair1", "randx1", "rerandx1") and in_pair:
                names[[gold, other]] = names[[other, gold]]
            fit = m[names]
            tok = toks[names]
            if view == "samelen":
                fit, tok = r, toks + 5000
            if view in ("rand1", "randx1", "rerand1", "rerandx1") and in_pair:
                rr, base = (r, 5000) if view.startswith("rand") else (r2, 9000)
                fit, tok = m.copy(), toks.copy()
                fit[[gold, other]] = rr[names][[gold, other]]
                tok[[gold, other]] = (toks + base)[names][[gold, other]]
            sigma = rng.uniform(0.5, 2.0)  # every pass its own normalisation scale
            logit = (s + fit) / sigma + offset[tok]
            push(view, "fn", i // 3)
            push(view, "occ", i)
            push(view, "n_cand", k)
            push(view, "gold_c", gold)
            push(view, "gold_tok", tok[gold])
            push(view, "right", bool(np.argmax(logit) == gold))
            push(view, "partner", partner if view in ("pair1", "rand1", "randx1", "rerand1", "rerandx1") else -1)
            push(view, "c_tok", tok)
            push(view, "c_len", np.ones(k, dtype=np.int16))
            push(view, "c_off", offset[tok].astype(np.float32))
            push(view, "c_logit", logit.astype(np.float32))
            push(view, "scale", sigma)
            # With every variable hidden the views are the same input: one scale per item.
            sigma_hid = 1.0 + (i % 7) / 5
            push(view, "c_hid", (fit / sigma_hid + offset[tok]).astype(np.float32))
            push(view, "scale_hid", sigma_hid)
            if view == "pair1":
                # The original code with the pair hidden: the original names' fit, identity tokens.
                sigma_ab = rng.uniform(0.5, 2.0)
                push(view, "c_hidab", (m / sigma_ab + offset[ident_tok]).astype(np.float32))
                push(view, "scale_hidab", sigma_ab)
            if view == "rand1":
                # The random pair's own code with the pair hidden: the random strings' fit.
                sigma_ab = rng.uniform(0.5, 2.0)
                push(view, "c_hidab", (fit / sigma_ab + offset[tok]).astype(np.float32))
                push(view, "scale_hidab", sigma_ab)
            push(view, "c_att", np.exp(s) / np.exp(s).sum())
            push(view, "c_u1", (fit + 0.1 * s).astype(np.float32))
            if view == "identity":
                sigma_id = sigma
            if view in ("rand1", "randx1", "rerand1", "rerandx1"):
                # A string that no variable carries has no structure term: the original names in
                # this pass, and this view's strings in the original pass.
                present = np.ones(k)
                if in_pair:
                    present[[gold, other]] = 0.0
                push(view, "c_alt", ((present * s + m) / sigma + offset[ident_tok]).astype(np.float32))
                push(view, "c_alt_id", ((present * s + fit) / sigma_id + offset[tok]).astype(np.float32))
        if in_pair:
            truth.append((s[gold] - s[other], m[gold] - m[other], r[gold] - r[other], r2[gold] - r2[other]))
    for view in views:
        for key, values in store[view].items():
            z[view + "." + key] = np.concatenate(values) if key.startswith("c_") else np.array(values)
    return z, np.array(truth)


def test_the_exchange_recovers_planted_terms():
    import routes_analysis as RA

    z, truth = planted()
    u = RA.units(z)
    assert len(u["S"]) == len(truth)
    # In raw units the exchange recovers the planted terms exactly, with natural names and with
    # random strings; in logits every pass has its own normalisation scale.
    assert np.allclose(u["S_raw"], truth[:, 0], atol=1e-4) and np.allclose(u["N_raw"], truth[:, 1], atol=1e-4)
    assert np.allclose(u["S_rand_raw"], truth[:, 0], atol=1e-4)
    assert np.allclose(u["N_rand_raw"], truth[:, 2], atol=1e-4)
    assert np.allclose(u["S_rerand_raw"], truth[:, 0], atol=1e-4)
    assert np.allclose(u["N_rerand_raw"], truth[:, 3], atol=1e-4)
    assert np.allclose(u["r_rand_hidden"], truth[:, 2], atol=1e-4)
    assert np.allclose(u["r_pair_hidden"], truth[:, 1], atol=1e-4)
    # The heads here see the structure only; the even spread keeps a tenth of it.
    assert np.allclose(u["N_att"], 0, atol=1e-4) and np.allclose(u["S_u1"], 0.1 * truth[:, 0], atol=1e-4)
    s = RA.summarize(z)
    d = s["decomposition"]
    assert d["n"] == len(truth) and d["context_shift"]["same_len"] < 1e-4
    assert d["context_shift"]["share_same_len"] == 1.0 and d["same_len"]["S"]["n"] == d["n"]
    raw, logits = d["tests"]["raw"], d["tests"]["logits"]
    assert raw["invariance_corr"] > 0.9999 and raw["invariance_slope"] == pytest.approx(1.0, abs=1e-3)
    assert raw["context_pair_corr"] > 0.9999 and raw["context_all_corr"] > 0.9999
    assert raw["invariance_n"] == raw["retest_n"] == len(truth)
    assert raw["retest_corr"] > 0.9999 and raw["invariance2_corr"] > 0.9999 and raw["context_rand_corr"] > 0.9999
    # Two sets of random strings have unrelated name terms.
    assert abs(raw["N_retest_corr"]) < 0.2
    # The scales of the passes blur the same comparisons in logits.
    assert logits["invariance_corr"] < raw["invariance_corr"] and logits["context_pair_corr"] < 0.999
    # Where the two strings are absent, their difference is the name term (up to the scales).
    assert logits["absent_n"] == len(truth)
    assert logits["absent_corr"] > 0.75 and logits["absent_rand_corr"] > 0.75 and logits["absent_mean_corr"] > 0.75
    assert "absent_corr" not in raw
    # The preference with random names, predicted from the original code: better with their fit.
    assert logits["renaming_n"] == len(truth)
    assert logits["renaming_corr"] > logits["renaming_S_corr"] + 0.05 and logits["renaming_corr"] > 0.8
    for block in ("identity", "exchanged", "unseen"):
        assert sum(d["choice"][block].values()) == pytest.approx(1.0)
    # The name term moves choices to b in the exchanged code: more where the context prefers it.
    bins = d["by_context"]
    assert bins[-1]["exchanged"]["b"] > bins[0]["exchanged"]["b"]
    assert sum(b["n"] for b in bins) == d["n"]
    assert s["views"]["identity"]["among"] == pytest.approx(
        np.mean([np.argmax(v) == g for v, g in zip(np.split(z["identity.c_logit"],
                np.cumsum(z["identity.n_cand"])[:-1]), z["identity.gold_c"])]))


def test_choices_skip_unusable_candidates():
    import routes_analysis as RA

    z = {
        "x.n_cand": np.array([3, 2]),
        "x.c_tok": np.array([5, 7, -1, 9, 9]),
        "x.c_logit": np.array([1.0, 0.5, 9.0, 3.0, 4.0], dtype=np.float32),
        "x.gold_c": np.array([1, 0]),
        "x.gold_tok": np.array([7, 9]),
    }
    # Item 0: the third candidate has no clean token; item 1: the second shares the right token.
    assert RA.choices(z, "x").tolist() == [0, 0]


@pytest.mark.parametrize("arch", ["gpt_bigcode", "llama"])
def test_raw_scores_are_the_linear_readout_of_the_stream(tmp_path, arch):
    """(logit - offset) x scale is the unembedding of the stream, with no normalisation: what
    routes_analysis calls raw units (LayerNorm for GPT-BigCode, RMSNorm for Llama)."""
    import torch

    from adapter import load_model
    from circuits import Readout
    from routes import final_stream

    _, options = small_checkpoint(tmp_path, arch)
    tok, model, layout = load_model(options[options.index("--model") + 1], "cpu")
    ids = torch.randint(0, len(tok), (3, 14), generator=torch.Generator().manual_seed(0))
    out = {}
    with final_stream(layout, out), torch.no_grad():
        logits = model(input_ids=ids).logits.float()
    readout = Readout(model, layout)
    resid = out["resid"].float()
    offset = readout.offset()
    offset = offset.float() if torch.is_tensor(offset) else torch.zeros(logits.shape[-1])
    raw = (logits - offset) * readout.scale(resid)
    stream = resid - resid.mean(-1, keepdim=True) if readout.centered else resid
    direct = stream @ (model.get_output_embeddings().weight.float() * readout.norm.weight.float()).T
    assert torch.allclose(raw, direct, atol=2e-3, rtol=1e-3)


@pytest.mark.parametrize("arch", ["gpt_bigcode", "llama"])
def test_routes_runs_on_a_small_model(tmp_path, arch):
    import routes_analysis as RA

    run, options = small_checkpoint(tmp_path, arch)
    run_experiment(options + ["--experiments", "routes", "--qk-heads", "2", "--route-pairs", "2"])
    out = json.loads((run / "results" / "routes.json").read_text())
    assert out["architecture"] == arch and len(out["copy_heads"]) == 2 and out["ks"] == [1, 2]
    assert out["views"] == ["identity", "samelen", "familiar", "pair1", "pair2", "rand1", "randx1", "rand2",
                            "randx2", "rerand1", "rerandx1", "rerand2", "rerandx2"]
    z = dict(np.load(run / "results" / "routes_items.npz"))
    n = out["n_occurrences_splitB"]
    flat = int(z["identity.n_cand"].sum())
    for view in out["views"]:
        g = lambda key: z[view + "." + key]  # noqa: E731
        assert len(g("right")) == n > 0
        keys = ["c_tok", "c_len", "c_logit", "c_att", "c_off"]
        if not view.startswith(("rand", "rerand")):
            keys += ["c_hid", "c_u1", "c_u2"]
            assert (g("scale_hid") > 0).all() and (g("scale_u1") > 0).all()
        if view.startswith("pair") or view in ("rand1", "rand2"):
            keys += ["c_hidab"]
            assert (g("scale_hidab") > 0).all()
        else:
            assert view + ".c_hidab" not in z
        if view.startswith(("rand", "rerand")):
            keys += ["c_alt", "c_alt_id"]
        else:
            assert view + ".c_alt" not in z and view + ".c_alt_id" not in z
        for key in keys:
            assert len(g(key)) == flat
        assert (g("scale") > 0).all() and np.isfinite(g("scale")).all()
        assert (g("c_len") >= 1).all()
        assert (g("n_cand") == z["identity.n_cand"]).all() and (g("fn") == z["identity.fn"]).all()
        assert (g("c_att") >= 0).all() and (g("c_att") <= 2.0001).all()
        if view in ("identity", "samelen", "familiar"):
            assert (g("partner") == -1).all()
    assert any((z[p + ".partner"] >= 0).any() for p in ("pair1", "pair2"))
    _, start = RA.offsets(z, "identity")
    for k in ("1", "2"):
        p, rand, randx = "pair" + k, "rand" + k, "randx" + k
        # The random views use the pair of the exchanged view.
        both = (z[rand + ".partner"] >= 0)
        assert both.any() and (z[rand + ".partner"][both] == z[p + ".partner"][both]).all()
        assert (z[randx + ".partner"] == z[rand + ".partner"]).all()
        # In an exchanged view a and b carry each other's first tokens, natural or random.
        items = np.nonzero(z[p + ".partner"] >= 0)[0]
        ia = start[items] + z["identity.gold_c"][items]
        ib = start[items] + z[p + ".partner"][items]
        assert (z[p + ".c_tok"][ia] == z["identity.c_tok"][ib]).all()
        assert (z[p + ".c_tok"][ib] == z["identity.c_tok"][ia]).all()
        items = np.nonzero(both)[0]
        ia = start[items] + z["identity.gold_c"][items]
        ib = start[items] + z[rand + ".partner"][items]
        assert (z[randx + ".c_tok"][ia] == z[rand + ".c_tok"][ib]).all()
        assert (z[randx + ".c_tok"][ib] == z[rand + ".c_tok"][ia]).all()
        # Only a and b are renamed: the other candidates keep their original first tokens.
        others = np.setdiff1d(np.arange(flat), np.concatenate([ia, ib]))
        rows = np.repeat(np.arange(n), z["identity.n_cand"])
        others = others[np.isin(rows[others], items)]
        assert (z[rand + ".c_tok"][others] == z["identity.c_tok"][others]).all()
        # The strings where they are absent: the other candidates keep their names, so they score
        # as in the view itself, and in the original code as in the original code; the random
        # string of a in randx is that of b in rand, scored in the same original pass.
        for view in (rand, randx):
            np.testing.assert_array_equal(z[view + ".c_alt"][others], z[view + ".c_logit"][others])
            np.testing.assert_array_equal(z[view + ".c_alt_id"][others], z["identity.c_logit"][others])
        np.testing.assert_array_equal(z[randx + ".c_alt_id"][ia], z[rand + ".c_alt_id"][ib])
        np.testing.assert_array_equal(z[randx + ".c_alt_id"][ib], z[rand + ".c_alt_id"][ia])
        # The original names are absent from the random code: their logits there differ from
        # those of the random strings that replace them.
        assert (z[rand + ".c_alt"][ia] != z[rand + ".c_logit"][ia]).mean() > 0.5
        # The second set of random strings: the same pair, other strings, exchanged likewise.
        rerand, rerandx = "rerand" + k, "rerandx" + k
        again = np.nonzero(z[rerand + ".partner"] >= 0)[0]
        assert len(again) and (z[rerand + ".partner"][again] == z[p + ".partner"][again]).all()
        ja = start[again] + z["identity.gold_c"][again]
        jb = start[again] + z[rerand + ".partner"][again]
        assert (z[rerandx + ".c_tok"][ja] == z[rerand + ".c_tok"][jb]).all()
        names_differ = (z[rerand + ".c_tok"][ja] != z[rand + ".c_tok"][ja]) | (z[rerand + ".c_tok"][jb] != z[rand + ".c_tok"][jb])
        assert names_differ.mean() > 0.5
    d = out["summary"]["decomposition"]
    assert d["n"] > 0 and d["tests"]["raw"]["invariance_n"] > 0
    assert d["tests"]["raw"]["invariance_corr"] is not None
    assert d["tests"]["logits"]["absent_n"] > 0 and d["tests"]["logits"]["absent_corr"] is not None
    # With every variable hidden, and names of the same length, the original and the exchanged
    # code are the same input (one character per token: same length means same positions).
    u = RA.units(z)
    assert u["same_len"].any()
    assert d["context_shift"]["same_len"] < 2e-3
    assert np.allclose(u["S"] + u["N"], u["d_orig"]) and np.allclose(u["S"] - u["N"], u["d_exch"])
    for view, cell in out["summary"]["views"].items():
        assert 0 <= cell["accuracy"] <= 1 and 0 <= cell["among"] <= 1 and 0 < cell["chance"] <= 1

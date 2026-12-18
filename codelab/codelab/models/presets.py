"""Named model sizes for training from scratch, each copied from the code that trained it.

    tinytracer-5.6m / -21m / -84m  tiny_scale/repro/generality.py SIZES (S, M, XL); 21m is the
                                   thesis model (optimus_train_new.py: 12 layers, 16 heads, 384)
    gpt_bigcode-19m / -158m        the ICLR StarCoder registry (codelab/experiments/
                                   starcoder_paper_experiments/models.json "small" / "large",
                                   built by its train.py: n_inner 4x, dropout 0, MQA)
    gpt_bigcode-19m-20l, llama-19m, gpt_neox-19m
                                   release_2026/other_models/models.py build_config(scale="small")
                                   (20 layers, hidden 192, 3 heads; dropout 0.1 as in the source)

Parameter counts at the sources' vocabularies (TinyPy 52, StarCoder 49152): 5.56M, 21.28M,
84.19M, 19.13M, 158.64M, 18.92M, 18.29M, 18.33M.

    config = presets.config("llama-19m", vocab_size=49152)
"""
STARCODER_VOCAB = 49152

PRESETS = {
    "tinytracer-5.6m": dict(family="tinytracer", n_layer=8, n_head=10, n_embd=240),
    "tinytracer-21m": dict(family="tinytracer", n_layer=12, n_head=16, n_embd=384),
    "tinytracer-84m": dict(family="tinytracer", n_layer=18, n_head=26, n_embd=624),
    "gpt_bigcode-19m": dict(family="gpt_bigcode", n_layer=24, n_embd=192, n_head=3, n_inner=768,
                            n_positions=1024, multi_query=True, attn_pdrop=0.0, embd_pdrop=0.0,
                            resid_pdrop=0.0, tie_word_embeddings=True, bos_token_id=0,
                            eos_token_id=0),
    "gpt_bigcode-158m": dict(family="gpt_bigcode", n_layer=20, n_embd=768, n_head=12,
                             n_inner=3072, n_positions=1024, multi_query=True, attn_pdrop=0.0,
                             embd_pdrop=0.0, resid_pdrop=0.0, tie_word_embeddings=True,
                             bos_token_id=0, eos_token_id=0),
    "gpt_bigcode-19m-20l": dict(family="gpt_bigcode", n_layer=20, n_embd=192, n_head=3,
                                n_inner=768, n_positions=8192, multi_query=True, attn_pdrop=0.1,
                                embd_pdrop=0.1, resid_pdrop=0.1, tie_word_embeddings=True,
                                bos_token_id=0, eos_token_id=0),
    "llama-19m": dict(family="llama", hidden_size=192, num_hidden_layers=20,
                      num_attention_heads=3, num_key_value_heads=3, intermediate_size=512,
                      max_position_embeddings=1024, rms_norm_eps=1e-5, attention_dropout=0.1,
                      tie_word_embeddings=True, bos_token_id=0, eos_token_id=0),
    "gpt_neox-19m": dict(family="gpt_neox", hidden_size=192, num_hidden_layers=20,
                         num_attention_heads=3, intermediate_size=768,
                         max_position_embeddings=1024, rotary_pct=0.25,
                         use_parallel_residual=True, layer_norm_eps=1e-5, attention_dropout=0.1,
                         hidden_dropout=0.1, tie_word_embeddings=True, bos_token_id=0,
                         eos_token_id=0),
}


def config(preset, vocab_size, **overrides):
    """The model config of a preset (a TinyTracerConfig or a transformers config).

    Example:
        cfg = config("tinytracer-21m", vocab_size=52)
        cfg = config("gpt_bigcode-19m", vocab_size=49152, n_positions=512)
    """
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; known: {sorted(PRESETS)}")
    kwargs = dict(PRESETS[preset], vocab_size=vocab_size, **overrides)
    family = kwargs.pop("family")
    if family == "tinytracer":
        from .tinytracer import TinyTracerConfig
        return TinyTracerConfig(**kwargs)
    from transformers import GPTBigCodeConfig, GPTNeoXConfig, LlamaConfig
    return {"gpt_bigcode": GPTBigCodeConfig, "llama": LlamaConfig,
            "gpt_neox": GPTNeoXConfig}[family](**kwargs)

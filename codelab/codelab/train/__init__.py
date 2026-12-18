"""Training: from scratch or continued, with one engine and named recipes (design §4.3).

    from codelab import train
    model = train.from_scratch("tinytracer-21m", stream, seed=2345)
    model = train.continue_training("Qwen/Qwen2.5-Coder-0.5B", stream,
                                    recipe=train.recipes.CPT_QWEN)

Both return a trained model from the store: the first call trains it (resuming from the
`.partial` folder after a crash), later calls with the same arguments reuse it.

    train.recipes      Recipe, LoRA and the named recipes (TINYTRACER, STARCODER_SMALL, ...)
    train.data         TokenStream, pack, Batches
    train.engine       train(model, recipe, streams, out): the loop itself
"""
from . import data, engine
from . import recipe as recipes
from .data import Batches, PackWriter, TokenStream, pack
from .engine import add_lora, merge_lora, train
from .recipe import (CPT_QWEN, CPT_SC2, RECIPES, STARCODER_158M, STARCODER_SMALL, TINYTRACER,
                     LoRA, Recipe)
from ..store import stored

__all__ = ["Recipe", "LoRA", "recipes", "TokenStream", "pack", "PackWriter", "Batches", "train",
           "trained_model", "from_scratch", "continue_training", "add_lora", "merge_lora",
           "TINYTRACER", "STARCODER_SMALL", "STARCODER_158M", "CPT_QWEN", "CPT_SC2", "RECIPES"]


def _load_trained(folder):
    import json
    from .. import models
    info = json.loads((folder / "history.json").read_text())
    model, _ = models.load(folder / info["final_snapshot"])
    return model


@stored("models", load=_load_trained, version=1)
def trained_model(model, recipe, data, replay=None, *, out):
    """A model trained with `recipe` on the token stream `data`, from the store if it exists.

    model   a preset name (models.presets.PRESETS: trained from scratch, initialised with
            recipe.seed, vocabulary from the stream) or a hub id / folder (continued training,
            the loaded model is also the KL / L2-SP reference)
    data    a TokenStream or the path of one; replay: the same, for recipe.replay_share

    Example:
        m = trained_model("tinytracer-5.6m", TINYTRACER.but(seed=3), TokenStream("d/train.bin"))
        m = trained_model("Qwen/Qwen2.5-Coder-0.5B", CPT_QWEN, "store/tokens/halfvar")
    """
    from .. import models
    data = data if isinstance(data, TokenStream) else TokenStream(data)
    if model in models.presets.PRESETS:
        net = models.new(model, vocab_size=data.vocab_size, seed=recipe.seed)
    else:
        net, _ = models.load(model)
    streams = {"main": data}
    if replay is not None:
        streams["replay"] = replay if isinstance(replay, TokenStream) else TokenStream(replay)
    train(net, recipe, streams, out)


def from_scratch(preset, data, recipe=TINYTRACER, seed=None, replay=None):
    """Train a fresh model of a preset (or reuse it from the store).

    Example:
        model = from_scratch("tinytracer-21m", TokenStream("work/data_p1/train.bin"), seed=2345)
    """
    recipe = recipe if seed is None else recipe.but(seed=seed)
    return trained_model(preset, recipe, data, replay)


def continue_training(base, data, recipe=CPT_QWEN, seed=None, replay=None):
    """Continue pretraining a pretrained model (or reuse the result from the store).

    Example:
        model = continue_training("Qwen/Qwen2.5-Coder-0.5B", stream, CPT_QWEN.but(lr=1e-4))
    """
    recipe = recipe if seed is None else recipe.but(seed=seed)
    return trained_model(base, recipe, data, replay)

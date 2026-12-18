"""TinyLM, the Tiny Language Model Framework: one framework for experiments on code language models, from tiny models trained
from scratch to pretrained 7B models.

A question is a folder questions/<topic>/<name>/ with README.md and experiment.py.
Results go automatically to the matching folder of the results tree.
"""
import os

for _name in [n for n in os.environ if n.startswith("CODELAB_")]:      # the framework's earlier name
    os.environ.setdefault("TINYLM_" + _name.removeprefix("CODELAB_"), os.environ[_name])

from . import results, runs, store  # noqa: E402
from .cli import cli  # noqa: E402

__all__ = ["cli", "results", "runs", "store"]

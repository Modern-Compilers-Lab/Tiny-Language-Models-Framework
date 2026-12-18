"""Standalone code models and training corpora adapted from tinylm."""

from .models import (
    MODEL_DEFAULTS,
    build_config,
    build_model,
    load_model,
    resolve_dataset,
)

__all__ = [
    "MODEL_DEFAULTS",
    "build_config",
    "build_model",
    "load_model",
    "resolve_dataset",
]

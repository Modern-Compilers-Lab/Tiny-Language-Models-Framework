"""Machine profile: where results and stored files go, and how jobs are submitted.

A profile is a small JSON file, one per machine, named by the environment variable
CODELAB_PROFILE. It is the only configuration file in CodeLab. Example:

    {
      "results": "/path/to/codelab_results",
      "store": "/path/to/codelab_store",
      "paths": {"aziz_checkpoints": "/path/to/paper/training"},
      "executors": {
        "cluster": {"type": "slurm",
                    "sbatch": ["-A", "myaccount", "-p", "nvidia", "--qos=nvidia"],
                    "gpu_flag": "--gres=gpu:a100:{gpus}",
                    "setup": ["module load gcc/12.2.0"]},
        "lanes": {"type": "lanes", "queue": "/path/to/codelab_lanes"}
      }
    }

Without a profile, CODELAB_RESULTS and CODELAB_STORE can be set directly.
"""
import json
import os
from pathlib import Path


class ProfileError(RuntimeError):
    pass


class MissingAsset(ProfileError):
    """This machine does not hold something the cell needs; the cell is skipped, not failed."""


def load():
    """Return the profile as a dict with at least the keys 'results' and 'store'."""
    profile = {}
    path = os.environ.get("CODELAB_PROFILE")
    if path:
        profile = json.loads(Path(path).expanduser().read_text())
    for key in ("results", "store"):
        env = os.environ.get(f"CODELAB_{key.upper()}")
        if env:
            profile[key] = env
        if key not in profile:
            raise ProfileError(
                f"No '{key}' folder is configured. Set CODELAB_PROFILE to a profile JSON file "
                f"(see codelab/profiles/example.json) or set CODELAB_{key.upper()}."
            )
        profile[key] = str(Path(os.path.expandvars(profile[key])).expanduser())
    profile.setdefault("executors", {})
    return profile


def path(name):
    """A named location from the profile's "paths" section, e.g. path("aziz_checkpoints").

    Experiments never hard-code machine paths: they ask for an asset by name, and each
    machine's profile says where it is. Missing names raise an error that lists known ones.
    """
    paths = load().get("paths", {})
    if name not in paths:
        raise MissingAsset(f"The profile has no path '{name}'. Known: {', '.join(sorted(paths)) or 'none'}. "
                           f"Add it under \"paths\" in the file named by CODELAB_PROFILE.")
    return Path(os.path.expandvars(paths[name])).expanduser()


def has(name):
    """True when the profile names the location, for assets that only some machines hold."""
    return name in load().get("paths", {})


def require_gpu():
    """Skip the cell (MissingAsset) on a machine without a GPU."""
    import torch
    if not torch.cuda.is_available():
        raise MissingAsset("this cell needs a GPU")


def smoke():
    """True when the experiment was started with --smoke: use tiny sizes, check the wiring."""
    return os.environ.get("CODELAB_SMOKE") == "1"


def results_root():
    return Path(load()["results"])


def store_root():
    return Path(load()["store"])

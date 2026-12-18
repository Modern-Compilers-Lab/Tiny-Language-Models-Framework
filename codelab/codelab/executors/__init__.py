"""Where cells run: on this machine, on a Slurm cluster, or on GPU lanes of a machine without Slurm.

The executors are named in the machine profile (see codelab/profile.py):
    "executors": {"cluster": {"type": "slurm", ...}, "lanes": {"type": "lanes", ...}}
"""
from .. import profile


class NotSubmitted(RuntimeError):
    """The executor refused a job, or the cluster did."""


from . import lanes, local, slurm  # noqa: E402  (they use NotSubmitted)

TYPES = {"slurm": slurm.Slurm, "lanes": lanes.Lanes}


def get(name):
    """The executor called `name` in the profile."""
    entries = profile.load()["executors"]
    if name not in entries:
        raise SystemExit(f"No executor '{name}' in the profile; known: {', '.join(entries) or 'none'}")
    entry = dict(entries[name])
    kind = entry.pop("type")
    return TYPES[kind](name, **entry)

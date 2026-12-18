"""Run the stored ablation script analyze_round2.py unchanged, with its module constant RB (the stored ablation-runs
folder it reads) pointed at a mirror folder. Usage: round2_on_mirror.py <analyze_round2.py> <mirror> <out> [<paired_calls.json>]."""
import hashlib
import importlib.util
import sys

script, mirror, out = sys.argv[1:4]
print("analyze_round2.py sha256", hashlib.sha256(open(script, "rb").read()).hexdigest())
spec = importlib.util.spec_from_file_location("analyze_round2", script)
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
A.RB = mirror
if len(sys.argv) > 4:                       # optional: record paired()'s unrounded returns, in call order
    import json
    calls, inner = [], A.paired

    def paired(a, b, rng, B=2000):
        r = inner(a, b, rng, B)
        calls.append(r)
        return r
    A.paired = paired
A.main(out)
if len(sys.argv) > 4:
    json.dump(calls, open(sys.argv[4], "w"))

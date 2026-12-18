"""A batch run reports failed cells, and skips cells whose data this machine does not hold."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = '''
from codelab import cli, profile

def run(case):
    if case == "missing":
        profile.path("not_on_this_machine")
    if case == "broken":
        raise ValueError("broken on purpose")

if __name__ == "__main__":
    cli(run, grid=dict(case={cases}))
'''


def batch(tmp_path, cases):
    folder = tmp_path / "questions/topic/example"
    folder.mkdir(parents=True)
    (folder / "README.md").write_text("# Example\n")
    (folder / "experiment.py").write_text(EXPERIMENT.replace("{cases}", repr(cases)))
    (tmp_path / "profile.json").write_text(json.dumps({"results": str(tmp_path / "results"), "store": str(tmp_path / "store")}))
    env = dict(os.environ, PYTHONPATH=str(ROOT), CODELAB_PROFILE=str(tmp_path / "profile.json"))
    for name in ("CODELAB_RESULTS", "CODELAB_STORE", "CODELAB_SMOKE"):     # they would win over the profile
        env.pop(name, None)
    return subprocess.run([sys.executable, str(folder / "experiment.py"), "--all"], env=env,
                          capture_output=True, text=True)


def test_failed_cell_fails_the_batch(tmp_path):
    out = batch(tmp_path, ["ok", "missing", "broken"])
    assert out.returncode == 1
    assert "1 done, 1 skipped, 1 failed" in out.stdout
    assert '"case": "broken"' in out.stdout


def test_missing_asset_is_skipped_without_a_traceback(tmp_path):
    out = batch(tmp_path, ["ok", "missing"])
    assert out.returncode == 0
    assert "1 done, 1 skipped, 0 failed" in out.stdout
    assert "Traceback" not in out.stdout + out.stderr

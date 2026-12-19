"""Core tests: run folders, results CSVs, the store, and the experiment command line."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

EXPERIMENT = '''
from tinylm import cli, results, store

@store.stored("toy")
def make_numbers(n, *, out):
    (out / "numbers.txt").write_text(" ".join(str(i) for i in range(n)))

def run(size, seed):
    folder = make_numbers(size)
    total = sum(int(x) for x in (folder / "numbers.txt").read_text().split())
    print("total", total)
    results.add("totals.csv", size=size, seed=seed, total=total)
    results.add("totals.csv", size=size, seed=seed, total=total + 1, extra="x")
    results.save("items.csv", [dict(i=i) for i in range(size)])
    if size == 99:
        raise RuntimeError("boom")

def summarize():
    table = results.read("totals.csv")
    results.add("summary.csv", rows=len(table), runs=table["run"].nunique())

if __name__ == "__main__":
    cli(run, grid=dict(size=[3, 5, 99], seed=[1, 2]), summarize=summarize)
'''


@pytest.fixture()
def env(tmp_path):
    question = tmp_path / "questions" / "toy" / "numbers"
    question.mkdir(parents=True)
    (question / "experiment.py").write_text(EXPERIMENT)
    (question / "README.md").write_text("# Toy\n")
    environment = dict(os.environ, TINYLM_RESULTS=str(tmp_path / "results"),
                       TINYLM_STORE=str(tmp_path / "store"), PYTHONPATH=str(ROOT))
    environment.pop("TINYLM_PROFILE", None)
    return tmp_path, question / "experiment.py", environment


def call(experiment, environment, *args):
    return subprocess.run([sys.executable, str(experiment), *args], env=environment,
                          capture_output=True, text=True)


def test_one_cell_writes_mirrored_run_folder(env):
    tmp, experiment, environment = env
    out = call(experiment, environment, "--size", "3", "--seed", "1")
    assert out.returncode == 0, out.stderr
    runs = list((tmp / "results" / "toy" / "numbers").iterdir())
    assert len(runs) == 1
    run = runs[0]
    assert "size-3_seed-1" in run.name
    config = json.loads((run / "config.json").read_text())
    assert config["status"] == "done" and config["cell"] == {"size": 3, "seed": 1}
    assert config["inputs"][0]["kind"] == "toy" and config["inputs"][0]["reused"] is False
    assert (run / "experiment.py").exists() and (run / "README.md").exists()
    assert "total 3" in (run / "log.txt").read_text()
    lines = (run / "totals.csv").read_text().splitlines()
    assert lines[0] == "size,seed,total,extra"           # new column added later
    assert lines[1] == "3,1,3," and lines[2] == "3,1,4,x"
    assert len((run / "items.csv").read_text().splitlines()) == 4


def test_store_reuse_and_all_and_failure_and_summary(env):
    tmp, experiment, environment = env
    out = call(experiment, environment, "--all")
    assert "reused toy/make_numbers" in out.stdout       # seed 2 reuses seed 1's numbers
    folders = list((tmp / "results" / "toy" / "numbers").iterdir())
    statuses = sorted(json.loads((f / "config.json").read_text())["status"] for f in folders)
    assert statuses == ["done"] * 4 + ["failed"] * 2
    status = call(experiment, environment, "--status").stdout
    assert status.splitlines()[-1] == "[tinylm] 4 done, 2 failed"
    assert sum(line.startswith("done") for line in status.splitlines()) == 4
    # --all again only reruns the failed cells
    dry = call(experiment, environment, "--all", "--dry-run").stdout
    assert dry.count("would run") == 2
    out = call(experiment, environment, "--summarize")
    assert out.returncode == 0, out.stderr
    summary = [f for f in (tmp / "results" / "toy" / "numbers").iterdir() if f.name.endswith("summary")]
    assert (summary[0] / "summary.csv").read_text().splitlines()[1] == "8,4"


def test_value_outside_the_grid_runs_with_a_note(env):
    _, experiment, environment = env
    out = call(experiment, environment, "--size", "4", "--seed", "1")
    assert out.returncode == 0 and "--size 4 is not one of this experiment's values: 3, 5, 99" in out.stderr
    assert "is not one of" not in call(experiment, environment, "--size", "3", "--seed", "1").stderr


def test_results_outside_run_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("TINYLM_RESULTS", str(tmp_path))
    monkeypatch.setenv("TINYLM_STORE", str(tmp_path))
    sys.path.insert(0, str(ROOT))
    from tinylm import results
    with pytest.raises(RuntimeError, match="No run is active"):
        results.add("x.csv", a=1)


def test_slurm_script_and_pairs():
    sys.path.insert(0, str(ROOT))
    from tinylm.executors.slurm import Slurm, _pairs
    assert _pairs(["-A", "acct", "-p", "nv", "--qos=q"]) == ["-A acct", "-p nv", "--qos=q"]
    text = Slurm("x", sbatch=["-A", "acct"], gpu_flag="--gres=gpu:a100:{gpus}").script(
        ["python", "e.py", "--seed", "1"], "/w", dict(gpus=2, hours=1.5), "job", "/logs")
    assert "#SBATCH --gres=gpu:a100:2" in text and "#SBATCH -t 01:30:00" in text
    assert "exec python e.py --seed 1" in text


def test_smoke_runs_are_labelled_and_ignored(env):
    tmp, experiment, environment = env
    out = call(experiment, environment, "--size", "3", "--seed", "1", "--smoke")
    assert out.returncode == 0, out.stderr
    folders = list((tmp / "results" / "toy" / "numbers").iterdir())
    assert folders[0].name.endswith("smoke")
    status = call(experiment, environment, "--status").stdout
    assert "done" not in status          # a smoke run does not count as a finished cell
    before = len(folders)
    out = call(experiment, environment, "--summarize")
    assert out.returncode == 3 and "nothing to summarize" in out.stdout
    assert len(list((tmp / "results" / "toy" / "numbers").iterdir())) == before      # and no empty folder is left
    assert "nothing to summarize" not in call(experiment, environment, "--smoke", "--summarize").stdout


def test_legacy_run(tmp_path, monkeypatch):
    monkeypatch.setenv("TINYLM_RESULTS", str(tmp_path / "r"))
    monkeypatch.setenv("TINYLM_STORE", str(tmp_path / "s"))
    sys.path.insert(0, str(ROOT))
    from tinylm import legacy, runs
    q = tmp_path / "questions" / "t" / "q"
    q.mkdir(parents=True)
    (q / "experiment.py").write_text("")
    script = tmp_path / "old.py"
    script.write_text("open('out.txt','w').write('42'); print('hello')")
    run = runs.start(q / "experiment.py", {"a": 1})
    try:
        result = legacy.run(script, outputs=["out.txt"])
    finally:
        runs.finish(run)
    assert result.returncode == 0 and "hello" in result.stdout_tail
    assert (run.folder / "out.txt").read_text() == "42"
    config = json.loads((run.folder / "config.json").read_text())
    assert config["legacy_scripts"][0]["sha256"]


def test_smoke_read_keeps_latest_run_per_cell(env, monkeypatch):
    tmp, experiment, environment = env
    for _ in range(2):
        out = call(experiment, environment, "--size", "3", "--seed", "1", "--smoke")
        assert out.returncode == 0, out.stderr[-800:]
    folders = list((tmp / "results" / "toy" / "numbers").iterdir())
    assert len(folders) == 2
    sys.path.insert(0, str(ROOT))
    monkeypatch.setenv("TINYLM_RESULTS", str(tmp / "results"))
    monkeypatch.setenv("TINYLM_STORE", str(tmp / "store"))
    monkeypatch.delenv("TINYLM_PROFILE", raising=False)
    from tinylm import results
    frame = results.read("totals.csv", question="toy/numbers", which="smoke")
    assert frame["run"].nunique() == 1 and len(frame) == 2

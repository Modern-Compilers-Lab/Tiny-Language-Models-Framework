"""The parts every experiment relies on: command line, run folders, results, store, executors, legacy scripts."""
import json
import multiprocessing
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tinylm import __main__ as commands  # noqa: E402
from tinylm import executors, legacy, profile, results, runs, store  # noqa: E402
from tinylm.cli import _cells, _parse_value  # noqa: E402
from tinylm.executors import lanes, slurm  # noqa: E402


@pytest.fixture()
def machine(tmp_path, monkeypatch):
    """A machine with empty results and store folders, and a question folder t/q."""
    monkeypatch.setenv("TINYLM_RESULTS", str(tmp_path / "results"))
    monkeypatch.setenv("TINYLM_STORE", str(tmp_path / "store"))
    monkeypatch.delenv("TINYLM_PROFILE", raising=False)
    monkeypatch.setattr(store, "FRESH", False)
    monkeypatch.setattr(store, "_made_here", set())
    question = tmp_path / "questions" / "t" / "q"
    question.mkdir(parents=True)
    (question / "experiment.py").write_text("")
    return tmp_path


def in_run(machine, cell, work, label=None, error=None):
    run = runs.start(machine / "questions/t/q/experiment.py", cell, label=label)
    try:
        work()
    finally:
        runs.finish(run, error)
    return run


def experiment(machine, body, grid, *args, **environment):
    """Write questions/t/q/experiment.py with run() = body, and call it."""
    file = machine / "questions/t/q/experiment.py"
    names = ", ".join(grid)
    file.write_text(f"import sys\nfrom tinylm import cli, results, profile\n\ndef run({names}):\n    {body}\n\n"
                    f"if __name__ == '__main__':\n    cli(run, grid={grid!r})\n")
    return subprocess.run([sys.executable, str(file), *args], capture_output=True, text=True,
                          env=dict(os.environ, PYTHONPATH=str(ROOT), **environment))


# ------------------------------------------------------------------ profile
def test_profile_sections_paths_and_messages(tmp_path, monkeypatch):
    for key in ("TINYLM_RESULTS", "TINYLM_STORE", "TINYLM_PROFILE"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(profile.ProfileError, match="No 'results' folder"):
        profile.load()
    monkeypatch.setenv("HERE", str(tmp_path))
    file = tmp_path / "p.json"
    file.write_text(json.dumps({"results": "$HERE/r", "store": "$HERE/s", "paths": {"data": "$HERE/d"}}))
    monkeypatch.setenv("TINYLM_PROFILE", str(file))
    assert profile.results_root() == tmp_path / "r" and profile.store_root() == tmp_path / "s"
    assert profile.path("data") == tmp_path / "d" and profile.has("data") and not profile.has("other")
    with pytest.raises(profile.MissingAsset, match="Known: data"):
        profile.path("other")
    monkeypatch.setenv("TINYLM_RESULTS", "/elsewhere")          # the variable wins over the file
    assert profile.results_root() == Path("/elsewhere")


def test_example_profile_is_valid(monkeypatch):
    monkeypatch.setenv("TINYLM_PROFILE", str(ROOT / "tinylm/profiles/example.json"))
    for name, entry in profile.load()["executors"].items():
        assert entry["type"] in executors.TYPES
        executors.get(name)


# ------------------------------------------------------------------ command line
@pytest.mark.parametrize("text, choices, expected", [
    ("0.01", [0.01, 0.1], 0.01), ("1e-2", [0.01, 0.1], 0.01), ("0.10", [0.01, 0.1], 0.1),
    ("1", [1.0, 2.0], 1.0), ("3", [1, 2], 3), ("True", [True, False], True), ("None", [None, "a"], None),
    ("alpha", ["alpha"], "alpha"), ("1", ["1", "2"], "1"), ("-3", [1], -3)])
def test_values_from_the_command_line_take_the_type_of_the_grid(text, choices, expected):
    value = _parse_value(text, choices)
    assert value == expected and type(value) is type(expected)


def test_cells_are_all_combinations_that_match():
    grid = dict(a=[1, 2], b=["x", "y", "z"])
    assert len(_cells(grid, {})) == 6
    assert _cells(grid, {"b": "y"}) == [{"a": 1, "b": "y"}, {"a": 2, "b": "y"}]


def test_a_missing_setting_is_an_error(machine):
    out = experiment(machine, "pass", dict(a=[1], b=[2]), "--a", "1")
    assert out.returncode == 2 and "give --b" in out.stderr


def test_exit_codes(machine):
    assert experiment(machine, "sys.exit(0)", dict(a=[1]), "--a", "1").returncode == 0
    assert experiment(machine, "sys.exit(4)", dict(a=[1]), "--a", "1").returncode == 4
    assert experiment(machine, "raise profile.MissingAsset('x')", dict(a=[1]), "--a", "1").returncode == 3
    assert experiment(machine, "1 / 0", dict(a=[1]), "--a", "1").returncode == 1
    states = [c["status"] for _, c in runs.list_runs("t/q", status=None)]
    assert sorted(states) == ["done", "failed", "failed", "skipped"]


def test_again_reruns_finished_cells_and_percent_signs_are_allowed(machine):
    grid = dict(a=["50%", "100%"])
    assert experiment(machine, "results.add('r.csv', x=a)", grid, "--all").returncode == 0
    assert "0 cell(s) to run" in experiment(machine, "pass", grid, "--all").stdout
    assert experiment(machine, "pass", grid, "--all", "--again", "--dry-run").stdout.count("would run") == 2
    assert experiment(machine, "pass", grid, "--help").returncode == 0


def test_a_refused_submission_is_reported_as_a_failure(machine):
    """No sbatch here (or one that refuses): the batch must not end with exit code 0."""
    bin_folder = machine / "bin"
    bin_folder.mkdir()
    (bin_folder / "sbatch").write_text("#!/bin/sh\necho 'Job 5 to start. Preempts: 77' >&2\n")
    (bin_folder / "sbatch").chmod(0o755)
    file = machine / "p.json"
    file.write_text(json.dumps({"executors": {"hpc": {"type": "slurm"}}}))
    out = experiment(machine, "pass", dict(a=["org/model", "b"]), "--all", "--on", "hpc", TINYLM_PROFILE=str(file),
                     PATH=f"{bin_folder}:{os.environ['PATH']}")
    assert out.returncode == 1 and out.stdout.count("NOT submitted") == 2 and "preempt others" in out.stdout


def test_unknown_executor(machine):
    out = experiment(machine, "pass", dict(a=[1]), "--all", "--on", "nowhere")
    assert out.returncode != 0 and "No executor 'nowhere'" in out.stderr


# ------------------------------------------------------------------ run folders
def test_run_names_are_safe_and_short():
    name = runs.run_name({"model": "org/a b", "list": list(range(400))}, "smoke")
    assert "/" not in name and " " not in name and len(name) < 240 and name.endswith("_smoke")
    other = runs.run_name({"model": "org/a b", "list": list(range(401))}, "smoke")
    assert name[18:] != other[18:]                # two long cells keep different names


def test_runs_in_the_same_second_get_their_own_folder(machine):
    folders = {in_run(machine, {"a": 1}, lambda: None).folder for _ in range(3)}
    assert len(folders) == 3 and len(runs.list_runs("t/q")) == 3


def test_output_and_errors_go_to_the_log_and_streams_are_restored(machine):
    before = sys.stdout, sys.stderr
    run = in_run(machine, {}, lambda: (print("to out"), print("to err", file=sys.stderr)), error=ValueError("bad"))
    log = (run.folder / "log.txt").read_text()
    assert "to out" in log and "to err" in log and "ValueError: bad" in log
    assert (sys.stdout, sys.stderr) == before and runs.current() is None
    assert run.config["status"] == "failed"


def test_an_experiment_outside_questions_is_an_error(tmp_path):
    with pytest.raises(RuntimeError, match="not inside a 'questions' folder"):
        runs.question_of(tmp_path / "x" / "experiment.py")


# ------------------------------------------------------------------ results
def test_results_round_trip_and_new_columns(machine):
    def work():
        for name in ("a.csv", "a.csv.gz"):
            results.add(name, x=1, text='comma, "quote"\nline', items=[1, 2], none=None)
            results.add(name, x=2, extra=0.5)
        results.save("empty.csv", [])
        results.save("sub/b.csv", [dict(p=1), dict(q=2)])
    in_run(machine, {"a": 1}, work)
    for name in ("a.csv", "a.csv.gz"):
        table = results.read(name, question="t/q")
        assert list(table.columns) == ["run", "x", "text", "items", "none", "extra"]
        assert table.text[0] == 'comma, "quote"\nline' and table["items"][0] == "[1, 2]"
        assert table.none.isna().all() and table.extra.tolist()[1] == 0.5
    assert len(results.read("sub/b.csv", question="t/q")) == 2
    with pytest.raises(results.NoRuns):                  # a file with no rows counts as no result
        results.read("empty.csv", question="t/q")


def test_a_column_called_run_is_refused(machine):
    import pandas as pd

    def work():
        for write in (lambda: results.add("x.csv", run=1), lambda: results.save("x.csv", [dict(run=1)]),
                      lambda: results.save("x.csv", pd.DataFrame(dict(run=[1])))):
            with pytest.raises(ValueError, match="cannot be called 'run'"):
                write()
    in_run(machine, {}, work)


def test_a_summary_may_save_what_it_read(machine):
    in_run(machine, dict(seed=1), lambda: results.add("x.csv", value=3))

    def summary():
        results.save("all.csv", results.read("x.csv", question="t/q"))
    in_run(machine, {}, summary, label="summary")
    assert list(results.read("x.csv", question="t/q").columns) == ["run", "value"]


def test_read_uses_the_latest_finished_run_and_never_summaries_or_smoke(machine):
    for value, label in [(1, None), (2, None), (3, "smoke")]:
        in_run(machine, {"a": 1}, lambda: results.add("r.csv", v=value), label=label)
        time.sleep(1.05)
    in_run(machine, {"a": 1}, lambda: results.add("r.csv", v=4), error=RuntimeError("x"))
    in_run(machine, {}, lambda: results.add("r.csv", v=5), label="summary")
    read = lambda **k: results.read("r.csv", question="t/q", **k).v.tolist()  # noqa: E731
    assert read() == [2]
    assert read(which="all") == [1, 2]
    assert read(which="smoke") == [3]
    assert read(which="all", include_failed=True) == [1, 2, 4]


def test_cell_folders_are_chosen_by_label_not_by_folder_name(machine):
    import pandas as pd
    for value, label in [(1, None), (2, "smoke"), (3, "summary"), (4, "summary-smoke")]:
        in_run(machine, {"a": value} if value < 3 else {}, lambda: results.add("r.csv", v=value), label=label)
    values = lambda **k: [pd.read_csv(f / "r.csv").v[0] for f in results.cell_folders("t/q", **k)]  # noqa: E731
    assert values() == [1]
    assert values(smoke=True) == [2]


# ------------------------------------------------------------------ store
CALLS = []


@store.stored("toys")
def build(n, options=None, *, out):
    CALLS.append(n)
    (out / "n.txt").write_text(str(n))
    if n == 13 and not (out / "second_try").exists():
        (out / "second_try").write_text("")
        raise RuntimeError("crash")


def test_store_key_depends_on_arguments_and_version_only(machine):
    CALLS.clear()
    assert build(1) == build(n=1) == build(1, None)
    assert build(1, {"a": 1, "b": 2}) == build(1, {"b": 2, "a": 1}) != build(1)
    assert CALLS == [1, 1]
    key = store.key_of
    assert len({key("f", 1, {"x": 1}), key("f", 2, {"x": 1}), key("f", 1, {"x": "1"}), key("g", 1, {"x": 1}),
                key("f", 1, {"x": True}), key("f", 1, {"x": [1]}), key("f", 1, {"y": 1})}) == 7
    with pytest.raises(TypeError, match="store key"):
        build({1, 2})


def test_a_crashed_item_is_resumed_not_reused(machine):
    with pytest.raises(RuntimeError, match="crash"):
        build(13)
    assert [p.suffix for p in (machine / "store/toys").iterdir()] == [".partial"]
    assert not store.list_items()
    folder = build(13)
    assert (folder / "second_try").exists() and len(store.list_items("toys")) == 1


def test_fresh_recomputes_once_per_process_and_keeps_the_old_item(machine, monkeypatch):
    CALLS.clear()
    build(1)
    monkeypatch.setattr(store, "FRESH", True)
    monkeypatch.setattr(store, "_made_here", set())       # as in a new process
    build(1), build(1)
    assert CALLS == [1, 1]
    assert len([p for p in (machine / "store/toys").iterdir() if ".old-" in p.name]) == 1


def test_two_functions_with_one_name_are_not_confused(machine):
    folder = build(1)
    item = json.loads((folder / "item.json").read_text())
    assert item["source"].endswith("test_infrastructure.py")
    (folder / "item.json").write_text(json.dumps(dict(item, source="questions/other/experiment.py")))
    with pytest.raises(RuntimeError, match="rename one of the two functions"):
        build(1)
    item.pop("source")                                     # items made before this check are still reused
    (folder / "item.json").write_text(json.dumps(item))
    assert build(1) == folder


def _hold(path, log, seconds):
    store._Lock.POLL_SECONDS = 0.05
    with store._Lock(path):
        with open(log, "a") as f:
            f.write("in\n")
        time.sleep(seconds)
        with open(log, "a") as f:
            f.write("out\n")


@pytest.mark.parametrize("stale", [False, True])
def test_only_one_process_holds_a_lock(tmp_path, stale):
    """Also when several processes find the same lock of a job that died."""
    lock, log = tmp_path / "x.lock", tmp_path / "log"
    if stale:
        lock.mkdir()
        (lock / "heartbeat").write_text("dead")
        os.utime(lock / "heartbeat", (1, 1))
    context = multiprocessing.get_context("fork")
    workers = [context.Process(target=_hold, args=(lock, log, 0.02)) for _ in range(12)]
    [w.start() for w in workers], [w.join(60) for w in workers]
    assert [w.exitcode for w in workers] == [0] * 12
    assert log.read_text().split() == ["in", "out"] * 12
    assert not lock.exists()


# ------------------------------------------------------------------ executors
@pytest.mark.parametrize("hours, text", [(1.999, "02:00:00"), (0.5, "00:30:00"), (30, "30:00:00"), (0, "00:01:00")])
def test_slurm_time_limit(hours, text):
    assert f"#SBATCH -t {text}" in slurm.Slurm("x").script(["python", "e.py"], "/w", dict(hours=hours), "j", "/l")


def test_slurm_script_settings(monkeypatch):
    monkeypatch.setenv("TINYLM_PROFILE", "/a b/p.json")
    script = slurm.Slurm("x", setup=["module load gcc"], python="/env/python").script(
        ["python", "e.py", "--m", "a b"], "/w x", {}, "j", "/l")
    assert "--gres" not in script and "module load gcc" in script
    assert "export TINYLM_PROFILE='/a b/p.json'" in script and "exec /env/python e.py --m 'a b'" in script
    assert subprocess.run(["bash", "-n"], input=script, text=True).returncode == 0


def test_slurm_submission(tmp_path, monkeypatch):
    sbatch = tmp_path / "sbatch"
    sbatch.write_text('#!/bin/sh\n[ "$1" = --test-only ] && echo "Job 1 to start" >&2 || echo "Submitted batch job 42"\n')
    sbatch.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    assert slurm.Slurm("x").submit(["python"], "/w", {}, "j", tmp_path / "logs").startswith("job 42")
    sbatch.write_text('#!/bin/sh\necho "invalid account" >&2; exit 1\n')
    with pytest.raises(executors.NotSubmitted, match="invalid account"):
        slurm.Slurm("x").submit(["python"], "/w", {}, "j", tmp_path / "logs")


def test_lanes_run_jobs_and_sort_them_by_outcome(tmp_path, monkeypatch):
    monkeypatch.setenv("TINYLM_X", "seen")
    queue = tmp_path / "queue"
    executor = lanes.Lanes("lanes", str(queue))
    python = [sys.executable, "-c"]
    show = "import os; print(os.environ['CUDA_VISIBLE_DEVICES'], os.environ['TINYLM_X'])"
    executor.submit(python + [show], tmp_path, dict(gpus=2), "good")
    executor.submit(python + ["raise SystemExit(3)"], tmp_path, {}, "skip")
    executor.submit(python + ["raise SystemExit(1)"], tmp_path, {}, "bad")
    executor.submit(python + ["1"], tmp_path / "gone", {}, "nofolder")      # must not stop the lane
    executor.submit(python + ["1"], tmp_path, dict(gpus=4), "toolarge")     # waits for a larger lane
    (queue / "running" / "20200101_old__lane1.json").write_text(json.dumps(   # the lane died in this job
        dict(name="old", command=python + ["1"], cwd=str(tmp_path), gpus=1)))
    lanes.worker(queue, [4, 5], "lane1", forever=False)
    found = {sub: sorted(p.name.split("_", 1)[1].split("__")[0] for p in (queue / sub).glob("*.json"))
             for sub in lanes.FOLDERS}
    assert found == dict(pending=["toolarge.json"], running=[], done=["good", "old"], skipped=["skip"],
                         failed=["bad", "nofolder"], logs=[])
    assert next((queue / "logs").glob("*good*")).read_text().strip() == "4,5 seen"


# ------------------------------------------------------------------ original scripts
def test_legacy_script_failures(machine):
    script = machine / "old.py"

    def work():
        script.write_text("raise SystemExit(2)")
        with pytest.raises(RuntimeError, match="exit code 2"):
            legacy.run(script)
        assert legacy.run(script, check=False).returncode == 2
        script.write_text("print('fine')")
        with pytest.raises(FileNotFoundError, match="did not write out.json"):
            legacy.run(script, outputs=["out.json"])
        script.write_text("import time; print('start', flush=True); time.sleep(60)")
        started = time.time()
        with pytest.raises(TimeoutError):
            legacy.run(script, timeout=2)
        assert time.time() - started < 20
        with pytest.raises(FileNotFoundError):
            legacy.run(machine / "none.py")
    in_run(machine, {}, work)


# ------------------------------------------------------------------ python -m tinylm
def test_module_commands(machine, monkeypatch, capsys):
    def call(*args):
        monkeypatch.setattr(sys, "argv", ["tinylm", *args])
        commands.main()
        return capsys.readouterr().out

    root = machine / "questions"
    call("new", "topic/my_question", "--root", str(root))
    assert (root / "topic/my_question/README.md").read_text().startswith("# My question")
    with pytest.raises(SystemExit, match="already exists"):
        call("new", "topic/my_question", "--root", str(root))
    file = root / "topic/my_question/experiment.py"
    environment = dict(os.environ, PYTHONPATH=str(ROOT))
    for option in ("--all", "--summarize"):               # the template runs as it is
        done = subprocess.run([sys.executable, str(file), option], capture_output=True, text=True, env=environment)
        assert done.returncode == 0, done.stderr
    assert call("runs", "topic/my_question").count("done") == 4
    build(1)
    assert "toys/build-" in call("store", "ls") and call("store", "ls", "models") == ""

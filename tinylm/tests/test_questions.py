"""Every question folder: documented, importable, and well-behaved on a machine that holds nothing yet."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = sorted(p.parent.relative_to(ROOT / "questions").as_posix() for p in ROOT.glob("questions/*/*/experiment.py"))
SECTIONS = ("Question", "Hypothesis", "How the experiment works", "How the results answer the question", "How to run it",
            "Results")


@pytest.fixture(scope="module")
def empty_machine(tmp_path_factory):
    folder = tmp_path_factory.mktemp("machine")
    environment = {k: v for k, v in os.environ.items() if not k.startswith(("TINYLM_", "CODELAB_"))}
    return dict(environment, TINYLM_RESULTS=str(folder / "results"), TINYLM_STORE=str(folder / "store"),
                CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))


def call(question, environment, *args):
    return subprocess.run([sys.executable, str(ROOT / "questions" / question / "experiment.py"), *args],
                          env=environment, capture_output=True, text=True, timeout=600)


def test_there_are_questions_and_every_folder_is_complete():
    assert len(QUESTIONS) > 30
    for folder in ROOT.glob("questions/*/*/"):
        if folder.name != "__pycache__" and any(folder.glob("*.py")):
            assert (folder / "experiment.py").exists() and (folder / "README.md").exists(), folder


@pytest.mark.parametrize("question", QUESTIONS)
def test_readme_explains_the_experiment(question):
    text = (ROOT / "questions" / question / "README.md").read_text()
    headings = [h.strip() for h in re.findall(r"^#+ (.*)$", text, flags=re.M)]
    missing = [s for s in SECTIONS if not any(s.lower() in h.lower() for h in headings)]
    assert not missing, f"README.md has no section {missing}; it has {headings}"
    assert re.search(r"^Status:", text, flags=re.M), "README.md has no Status line"


@pytest.mark.parametrize("question", QUESTIONS)
def test_experiment_lists_its_cells(question, empty_machine):
    for option in ("--help", "--status"):
        out = call(question, empty_machine, option)
        assert out.returncode == 0, out.stderr[-1500:]
    cells = [line.split("{", 1)[1] for line in out.stdout.splitlines() if line.startswith("not run")]
    assert cells and len(cells) == len(set(cells)), "no cells, or the same cell twice"
    dry = call(question, empty_machine, "--all", "--dry-run")
    assert dry.returncode == 0 and dry.stdout.count("would run:") == len(cells), dry.stderr[-1500:]


@pytest.mark.parametrize("question", QUESTIONS)
def test_summary_without_results_is_skipped_not_an_error(question, empty_machine):
    if "summarize=" not in (ROOT / "questions" / question / "experiment.py").read_text():
        pytest.skip("this experiment has no summary step")
    out = call(question, empty_machine, "--summarize")
    assert out.returncode in (0, 3), out.stderr[-1500:]

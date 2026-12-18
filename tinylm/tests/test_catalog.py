"""The lists of `python -m tinylm list`, and the rule that TinyLM uses nothing outside its own folder."""
import os
import re
import subprocess
import sys
from pathlib import Path

from tinylm import catalog

ROOT = Path(__file__).resolve().parents[1]


def test_lists_agree_with_the_code():
    sys.path.insert(0, str(ROOT / "originals"))
    try:
        from other_models import benchmark_suite, source_downloads
        assert set(catalog.BENCHMARKS) == set(benchmark_suite.BENCHMARKS)
        assert set(catalog.CORPORA) == set(source_downloads.REPOSITORIES)
    finally:
        sys.path.remove(str(ROOT / "originals"))


def test_every_list_prints():
    out = subprocess.run([sys.executable, "-m", "tinylm", "list"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    for expected in ("tinytracer-21m", "gpt_bigcode-19m", "alpha", "codeparrot", "bifi", "coverage", *(q[0] for q in catalog.questions())):
        assert expected in out, expected


def test_tinylm_is_self_contained():
    """No Python file or installation command of TinyLM names a folder of the repository outside tinylm/."""
    outside = re.compile(r"release_202[56]|code_tracing_demo|requirements\.txt")
    bad = [f"{p.relative_to(ROOT)}: {line.strip()[:100]}"
           for folder in ("tinylm", "questions", "originals") for suffix in ("*.py", "*.sh", "*.sbatch")
           for p in (ROOT / folder).rglob(suffix) for line in p.read_text().splitlines() if outside.search(line)]
    assert not bad, "\n".join(bad)


def test_documentation_names_every_option_and_command():
    text = (ROOT / "DOCUMENTATION.md").read_text()
    options = set(re.findall(r'add_argument\("(--[a-z-]+)"', (ROOT / "tinylm/cli.py").read_text()))
    commands = set(re.findall(r'add_parser\("(\w+)"', (ROOT / "tinylm/__main__.py").read_text()))
    missing = [o for o in options if f"`{o}" not in text] + [c for c in commands if f"python -m tinylm {c}" not in text]
    assert not missing


def test_links_of_the_documentation_exist():
    for name in ("DOCUMENTATION.md", "README.md", "originals/README.md"):
        page = ROOT / name
        for link in re.findall(r"\]\((?!https?:|#|mailto:)([^)#]+)", page.read_text()):
            assert (page.parent / link).exists(), f"{name}: {link}"


def test_the_earlier_environment_names_still_work():
    """The framework was called CodeLab: CODELAB_RESULTS is read when TINYLM_RESULTS is not set."""
    code = "from tinylm import profile; print(profile.load()['results'])"
    base = {k: v for k, v in os.environ.items() if not k.startswith(("CODELAB_", "TINYLM_"))}
    for given, expected in (({"CODELAB_RESULTS": "/a"}, "/a"), ({"CODELAB_RESULTS": "/a", "TINYLM_RESULTS": "/b"}, "/b")):
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True,
                             env={**base, "CODELAB_STORE": "/s", **given}).stdout
        assert out.strip() == expected

"""The hook in tests/conftest.py makes pytest record each test's file and node ID with
its result, and .github/scripts/verification.py counts a result only for the test that
it names. Through pytest's own JUnit writer, that must be the test that ran."""
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

TESTS = Path(__file__).resolve().parents[1]  # orthanc/tests
SCRIPT = TESTS.parents[1] / ".github" / "scripts" / "verification.py"

TEST_FILE = """\
import pytest


@pytest.mark.parametrize("v", ["a::b[c]", "plain"])
def test_x(v):
    pass
"""


def verification(monkeypatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("verification", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "verification", module)
    spec.loader.exec_module(module)
    return module


def test_a_result_names_the_file_of_the_test_that_ran(tmp_path, monkeypatch):
    # pytest's writer turns an emoji into the text #x1F600, so a result of the folder 😀
    # could name the folder #x1F600: only the first runs here.
    unit = tmp_path / "tests" / "unit"
    for folder in ("😀", "#x1F600"):
        (unit / folder).mkdir(parents=True)
        (unit / folder / "test_x.py").write_text(TEST_FILE, encoding="utf-8")
    shutil.copy(TESTS / "conftest.py", tmp_path / "tests" / "conftest.py")
    out = tmp_path / "out.xml"
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         f"--junitxml={out}", "tests/unit/😀"],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr

    v = verification(monkeypatch)
    monkeypatch.setattr(v, "ROOT", tmp_path)
    results = v.parse_junit(out.read_text(encoding="utf-8"))
    assert sorted(results) == [
        ("tests/unit/😀/test_x.py", "", "test_x[a::b[c]]"),
        ("tests/unit/😀/test_x.py", "", "test_x[plain]"),
    ]

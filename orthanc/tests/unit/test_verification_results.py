"""The hook in tests/conftest.py makes pytest record with each result which test ran: its
file and node ID, its check IDs and where its code starts. .github/scripts/verification.py
counts a result only for that test. These tests run pytest itself, with its own JUnit
writer."""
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


# Evidence tests of every form, then code that pytest runs but the script does not list.
EVIDENCE_FILE = """\
from unittest import mock

import pytest

from tests.unit.shared import test_imported


@mock.patch("os.getcwd")
@pytest.mark.verifies("VER-001.1")
def test_wrapped(getcwd):
    pass


@pytest.mark.parametrize(
    "v",
    ["a", "b"],
)
@pytest.mark.verifies("VER-001.2", "VER-001.1")
def test_cases(v):
    pass


class TestGroup:
    class TestNested:
        @pytest.mark.verifies("VER-001.1")
        def test_method(self):
            pass


class TestInherits(TestGroup.TestNested):
    pass


@pytest.mark.verifies("VER-001.1")
def test_replaced():
    raise AssertionError


def test_replaced():
    pass


@pytest.mark.verifies("VER-001.1")
def test_replaced_in_if():
    raise AssertionError


if True:

    @pytest.mark.verifies("VER-001.1")
    def test_replaced_in_if():
        pass

    @pytest.mark.verifies("VER-001.1")
    def test_only_in_if():
        pass


@pytest.mark.parametrize("v", [pytest.param(1, marks=pytest.mark.verifies("VER-001.1"))])
def test_id_on_a_case(v):
    pass


def test_not_evidence():
    pass
"""


def run_pytest(folder: Path, target: str) -> str:
    """Run pytest in a folder with a copy of our conftest.py: its JUnit XML."""
    shutil.copy(TESTS / "conftest.py", folder / "tests" / "conftest.py")
    out = folder / "out.xml"
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         f"--junitxml={out}", target],
        cwd=folder, capture_output=True, text=True, check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return out.read_text(encoding="utf-8")


def test_a_result_counts_only_for_the_code_that_ran(tmp_path, monkeypatch):
    unit = tmp_path / "tests" / "unit"
    unit.mkdir(parents=True)
    for package in (unit.parent, unit):
        (package / "__init__.py").touch()
    (unit / "shared.py").write_text(
        'import pytest\n\n\n@pytest.mark.verifies("VER-001.1")\ndef test_imported():\n    pass\n')
    (unit / "test_x.py").write_text(EVIDENCE_FILE)

    v = verification(monkeypatch)
    monkeypatch.setattr(v, "ROOT", tmp_path)
    results = v.Results(junit=v.parse_junit(run_pytest(tmp_path, "tests/unit/test_x.py")))
    tests, errors = v.scan_python("tests/unit/test_x.py", EVIDENCE_FILE)
    assert errors == []

    assert {t.name: list(results.cases_run(t)) for t in tests} == {
        "test_wrapped": [None],
        "test_cases": ["a", "b"],
        "TestGroup::TestNested::test_method": [None],
        "test_replaced": [],
        "test_replaced_in_if": [],
    }
    assert sorted(v.other_code(v.Found(tests=tests), results)) == [
        f"tests/unit/test_x.py::{name}" for name in (
            "TestInherits::test_method", "test_id_on_a_case", "test_imported",
            "test_only_in_if", "test_replaced", "test_replaced_in_if")
    ]


def test_a_result_names_the_file_of_the_test_that_ran(tmp_path, monkeypatch):
    # pytest's writer turns an emoji into the text #x1F600, so a result of the folder 😀
    # could name the folder #x1F600: only the first runs here.
    unit = tmp_path / "tests" / "unit"
    for folder in ("😀", "#x1F600"):
        (unit / folder).mkdir(parents=True)
        (unit / folder / "test_x.py").write_text(TEST_FILE, encoding="utf-8")
    xml = run_pytest(tmp_path, "tests/unit/😀")

    v = verification(monkeypatch)
    monkeypatch.setattr(v, "ROOT", tmp_path)
    results = v.parse_junit(xml)
    assert sorted(results) == [
        ("tests/unit/😀/test_x.py", "", "test_x[a::b[c]]"),
        ("tests/unit/😀/test_x.py", "", "test_x[plain]"),
    ]

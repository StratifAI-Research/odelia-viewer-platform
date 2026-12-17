"""Tests for verification.py: python3 -m unittest discover -s .github/scripts"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock
from xml.sax.saxutils import quoteattr

sys.path.insert(0, str(Path(__file__).parent))

import verification as v

ITEM = """\
# VER-007: Example item

- **Requirements:** FR-AB-001, FR-AB-002
- **Hazards:** HAZ-001

## Acceptance criterion

Things work.

## Notes

Free text is allowed in other sections.

## Checks

### VER-007.1

The first thing works.

### VER-007.2

The second thing
works too.
"""

PY_TEST = '''\
import pytest


@pytest.mark.verifies("VER-007.1")
def test_first():
    assert True


@pytest.mark.verifies("VER-007.1", "VER-007.2")
@pytest.mark.parametrize("x", [1, 2])
def test_both(x):
    assert x


class TestGroup:
    @pytest.mark.verifies("VER-007.2")
    def test_in_class(self):
        assert True


def test_not_evidence():
    assert True
'''

JS_TEST = """\
describe('panel', () => {
  it('submits the result on screen [VER-007.2]', async () => {
    expect(1).toBe(1);
  });

  it(
    'a long title that Prettier wraps onto its own line [VER-007.1]',
    async () => {
      expect(2).toBe(2);
    }
  );

  it('is not evidence', () => {});
});
"""


RESULTS_ROOT: list[Path] = []  # the repository of the test that is running, for junit()


# What ran under a test's name, when not the evidence test there: its check IDs and line.
Ran = tuple[list[str], int]


def junit(cases: list[tuple[str, str, str]], ran: dict[str, Ran] | None = None) -> str:
    """cases: (test, name, status) with status passed/failed/skipped. test is either the
    classname pytest writes when it runs in orthanc/ (tests.test_x.TestGroup) or a file
    of the repository with its classes (tests/test_x.py::TestGroup). Each result records
    as JSON which test ran, as orthanc/tests/conftest.py makes pytest do: the evidence
    test of that name in the file, or with ran, by name, another one."""
    body = ""
    for test, name, status in cases:
        if "/" in test:
            file, *classes = test.split("::")
        else:
            parts = test.split(".")
            k = next((i for i, part in enumerate(parts) if part[:1].isupper()), len(parts))
            file, classes = "orthanc/" + "/".join(parts[:k]) + ".py", parts[k:]
        path = RESULTS_ROOT[-1] / file
        tests = v.scan_python(file, path.read_text())[0] if path.is_file() else []
        test_name = "::".join([*classes, name.partition("[")[0]])
        checks, line = (ran or {}).get(name) or next(
            ((t.checks, t.line) for t in tests if t.name == test_name), ([], 1))
        record = {
            "verification_path": str(path),
            "verification_nodeid": "::".join([file.removeprefix("orthanc/"), *classes, name]),
            "verification_checks": checks,
            "verification_source": [str(path), line - 1],  # pytest counts lines from 0
        }
        props = "<properties>" + "".join(
            f"<property name={quoteattr(key)} value={quoteattr(json.dumps(value))}/>"
            for key, value in record.items()) + "</properties>"
        inner = {"passed": "", "failed": "<failure message='x'/>",
                 "skipped": "<skipped message='no GPU'/>"}[status]
        body += f'<testcase classname={quoteattr(test)} name={quoteattr(name)}>{props}{inner}</testcase>'
    return f'<testsuites><testsuite name="pytest">{body}</testsuite></testsuites>'


ALL_PASS = [
    ("tests.test_x", "test_first", "passed"),
    ("tests.test_x", "test_both[1]", "passed"),
    ("tests.test_x", "test_both[2]", "passed"),
    ("tests.test_x.TestGroup", "test_in_class", "passed"),
]


class Repo(unittest.TestCase):
    """A throwaway repository with one item and one Python test file, in a folder of its
    own, where a clone of odelia-viewer can be put next to it."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "odelia-viewer-platform"
        self.root.mkdir()
        RESULTS_ROOT.append(self.root)
        self.addCleanup(RESULTS_ROOT.pop)
        patcher = mock.patch.object(v, "ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.write("verification/VER-007/README.md", ITEM)
        self.write("orthanc/tests/test_x.py", PY_TEST)
        self.env: dict[str, str] = {}

    def write(self, path: str, text: str) -> Path:
        p = self.root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        return p

    def edit(self, path: str, old: str, new: str) -> None:
        p = self.root / path
        text = p.read_text()
        self.assertIn(old, text)
        p.write_text(text.replace(old, new, 1))

    def run_cmd(self, *argv: str) -> tuple[int, str]:
        out = io.StringIO()
        with redirect_stdout(out), mock.patch.dict("os.environ", {}, clear=False) as env:
            for name in ("GITHUB_ACTIONS", "GITHUB_STEP_SUMMARY", "GITHUB_REPOSITORY",
                         "GITHUB_SHA"):
                env.pop(name, None)
            env.update(self.env)
            code = v.main(list(argv))
        return code, out.getvalue()

    def lock(self, *argv: str) -> None:
        """lock, unless given other results with results in which every Python evidence
        test here passed: lock records their cases."""
        if "--results" not in argv:
            argv = (*argv, "--results", str(self.write("lock-results.xml", junit(self.passing()))))
        code, out = self.run_cmd("lock", *argv)
        self.assertEqual(code, 0, out)

    def passing(self) -> list[tuple[str, str, str]]:
        """ALL_PASS, and a passing run of every other Python evidence test here."""
        cases = list(ALL_PASS)
        results = v.Results(junit=v.parse_junit(junit(cases)))
        for t in v.gather(None).tests:
            if t.kind == "python" and not t.repo and not results.cases_run(t):
                cls, _, func = t.name.rpartition("::")
                cases.append((t.path + "".join("::" + c for c in cls.split("::") if c), func,
                              "passed"))
        return cases

    def report(self, *argv: str) -> str:
        """The report, or the plan without results, that check writes with --output."""
        path = self.root.parent / "report.md"
        self.run_cmd("check", *argv, "--output", str(path))
        return path.read_text()

    def read(self, path: str) -> str:
        return (self.root / path).read_text()

    def check(self, *cases: tuple[str, str, str]) -> tuple[int, str]:
        if not cases:
            return self.run_cmd("check")
        results = self.write("results.xml", junit(list(cases)))
        return self.run_cmd("check", "--results", str(results))


TEMPLATE = Path(__file__).parents[2] / "verification" / "TEMPLATE.md"


class Items(unittest.TestCase):
    def parse(self, text: str, path: str = "verification/VER-007/README.md"):
        return v.parse_item(text, path)

    def test_valid(self) -> None:
        item, errors = self.parse(ITEM)
        self.assertEqual(errors, [])
        self.assertEqual(item.requirements, ["FR-AB-001", "FR-AB-002"])
        self.assertEqual(item.hazards, ["HAZ-001"])
        self.assertEqual([c.id for c in item.checks], ["VER-007.1", "VER-007.2"])
        self.assertEqual(v.wording(item.checks[1].text), "The second thing works too.")

    def test_folder_name_must_match(self) -> None:
        _, errors = self.parse(ITEM, "verification/VER-008/README.md")
        self.assertTrue(any("folder must be named VER-007" in e for e in errors))

    def test_comments_are_ignored(self) -> None:
        text = ITEM.replace("HAZ-001", "HAZ-001 <!-- or none -->").replace(
            "The first thing works.", "<!-- guidance -->\nThe first thing works.")
        item, errors = self.parse("<!-- note -->\n" + text)
        self.assertEqual(errors, [])
        self.assertEqual(item.hazards, ["HAZ-001"])
        self.assertEqual(v.wording(item.checks[0].text), "The first thing works.")

    @unittest.skipUnless(TEMPLATE.exists(), "the template lives in odelia-viewer-platform")
    def test_template_is_a_valid_item(self) -> None:
        text = TEMPLATE.read_text().replace("NNN", "999")
        item, errors = self.parse(text, "verification/VER-999/README.md")
        self.assertEqual(errors, [])
        self.assertEqual([c.id for c in item.checks], ["VER-999.1", "VER-999.2"])
        self.assertNotIn("<!--", item.criterion + "".join(c.text for c in item.checks))

    def test_bad_title(self) -> None:
        item, errors = self.parse("# Example\n")
        self.assertIsNone(item)
        self.assertIn("first line", errors[0])

    def test_check_must_belong_to_the_item(self) -> None:
        _, errors = self.parse(ITEM.replace("### VER-007.2", "### VER-009.2"))
        self.assertTrue(any("VER-009.2" in e for e in errors))

    def test_duplicate_check(self) -> None:
        _, errors = self.parse(ITEM.replace("### VER-007.2", "### VER-007.1"))
        self.assertTrue(any("appears twice" in e for e in errors))

    def test_empty_check(self) -> None:
        _, errors = self.parse(ITEM.replace("The first thing works.", ""))
        self.assertTrue(any("VER-007.1 has no text" in e for e in errors))

    def test_requirements_needed(self) -> None:
        _, errors = self.parse(ITEM.replace("FR-AB-001, FR-AB-002", ""))
        self.assertTrue(any("Requirements" in e for e in errors))

    def test_hazards_may_be_none(self) -> None:
        item, errors = self.parse(ITEM.replace("HAZ-001", "none"))
        self.assertEqual(errors, [])
        self.assertEqual(item.hazards, [])

    def test_bad_hazard(self) -> None:
        _, errors = self.parse(ITEM.replace("HAZ-001", "HAZ-1"))
        self.assertTrue(any("HAZ-1" in e for e in errors))

    def test_missing_sections(self) -> None:
        _, errors = self.parse(ITEM.split("## Acceptance criterion")[0])
        self.assertTrue(any("Acceptance criterion" in e for e in errors))
        self.assertTrue(any("Checks" in e for e in errors))


class Scanning(unittest.TestCase):
    def test_python(self) -> None:
        tests, errors = v.scan_python("t/test_x.py", PY_TEST)
        self.assertEqual(errors, [])
        self.assertEqual(
            {t.name: t.checks for t in tests},
            {"test_first": ["VER-007.1"], "test_both": ["VER-007.1", "VER-007.2"],
             "TestGroup::test_in_class": ["VER-007.2"]},
        )
        # Where each test starts: its first decorator.
        self.assertEqual([t.line for t in tests], [4, 9, 16])

    def test_python_fingerprint_covers_decorators(self) -> None:
        a, _ = v.scan_python("t/test_x.py", PY_TEST)
        b, _ = v.scan_python("t/test_x.py", PY_TEST.replace("[1, 2]", "[1]"))
        self.assertNotEqual(a[1].fingerprint, b[1].fingerprint)
        self.assertEqual(a[0].fingerprint, b[0].fingerprint)

    def test_python_class_mark_rejected(self) -> None:
        text = '@pytest.mark.verifies("VER-007.1")\nclass TestA:\n    def test_a(self): pass\n'
        _, errors = v.scan_python("t/test_x.py", text)
        self.assertTrue(any("not on the class" in e for e in errors))

    def test_python_id_must_be_literal(self) -> None:
        text = 'ID = "VER-007.1"\n@pytest.mark.verifies(ID)\ndef test_a(): pass\n'
        _, errors = v.scan_python("t/test_x.py", text)
        self.assertTrue(any("written out as strings" in e for e in errors))

    def test_jest(self) -> None:
        tests, errors = v.scan_js("src/x.test.tsx", JS_TEST)
        self.assertEqual(errors, [])
        self.assertEqual(
            {t.name: t.checks for t in tests},
            {"submits the result on screen [VER-007.2]": ["VER-007.2"],
             "a long title that Prettier wraps onto its own line [VER-007.1]": ["VER-007.1"]},
        )
        # Where each test starts: the it( line, also when the title is on the next one.
        self.assertEqual([t.line for t in tests], [2, 6])

    def test_label(self) -> None:
        self.assertEqual(v.label("handles [x] and \\ [VER-007.1, VER-007.2]"),
                         "handles \\[x\\] and \\\\")

    def test_jest_unclosed_string_of_escapes_is_fast(self) -> None:
        # Took seconds, and twice as long for each further escape, before the fix.
        start = time.perf_counter()
        v.scan_js("x.test.ts", "it('" + "\\a" * 26 + "\nit('b [VER-007.1]', () => {\n});\n")
        self.assertLess(time.perf_counter() - start, 1)

    def test_jest_fingerprint_is_the_test_body(self) -> None:
        a, _ = v.scan_js("src/x.test.tsx", JS_TEST)
        b, _ = v.scan_js("src/x.test.tsx", JS_TEST.replace("toBe(1)", "toBe(3)"))
        self.assertNotEqual(a[0].fingerprint, b[0].fingerprint)
        self.assertEqual(a[1].fingerprint, b[1].fingerprint)

    def test_jest_malformed_tags_rejected(self) -> None:
        text = JS_TEST.replace("[VER-007.2]", "[VER-07.2]").replace("'is not evidence'",
                                                                    "'is evidence [ver-007.1]'")
        tests, errors = v.scan_js("src/x.test.tsx", text)
        self.assertEqual([t.name for t in tests],
                         ["a long title that Prettier wraps onto its own line [VER-007.1]"])
        self.assertEqual(errors, ["src/x.test.tsx:2: [VER-07.2] is not a check ID like [VER-042.4]",
                                  "src/x.test.tsx:13: [ver-007.1] is not a check ID like [VER-042.4]"])

    def test_python_malformed_id_rejected(self) -> None:
        _, errors = v.scan_python("t/test_x.py", '@pytest.mark.verifies("VER-42.1")\ndef test_a(): pass\n')
        self.assertEqual(errors, ["t/test_x.py:1: 'VER-42.1' is not a check ID like \"VER-042.1\""])

    def test_jest_describe_rejected(self) -> None:
        _, errors = v.scan_js("src/x.test.tsx", "describe('panel [VER-007.1]', () => {\n});\n")
        self.assertTrue(any("describe" in e for e in errors))


class Check(Repo):
    def test_files_with_other_than_ascii_names(self) -> None:
        # Read through git, which quotes such names unless asked not to.
        name = "orthanc/tests/é 😀/test_e.py"
        self.write(name, '@pytest.mark.verifies("VER-007.2")\ndef test_e(): pass\n')
        git(self.root, "init", "-q")
        git(self.root, "add", "-A")
        self.assertIn(name, v.tracked_files())
        self.lock("--results", str(self.write("r.xml", junit([*ALL_PASS, (name, "test_e", "passed")]))))
        self.assertIn(f"{name}::test_e", json.loads(self.read("verification/evidence.json"))["tests"])
        code, out = self.check(*ALL_PASS)
        self.assertEqual(code, 1)
        self.assertIn(f"{name}::test_e (for VER-007.2) did not run", out)

    def test_missing_list(self) -> None:
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("evidence.json is missing", out)

    def test_ok_after_lock(self) -> None:
        self.lock()
        self.assertEqual(self.check(*ALL_PASS)[0], 0)

    def test_unknown_check_id(self) -> None:
        self.edit("orthanc/tests/test_x.py", '"VER-007.1")\ndef test_first', '"VER-007.9")\ndef test_first')
        code, out = self.run_cmd("lock")
        self.assertEqual(code, 1)
        self.assertIn("VER-007.9, which is not a check", out)

    def test_new_evidence_needs_the_list(self) -> None:
        self.lock()
        self.write("orthanc/tests/test_y.py", '@pytest.mark.verifies("VER-007.2")\ndef test_y(): pass\n')
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("test_y is marked as evidence for VER-007.2 but is not on the evidence list", out)

    def test_deleted_evidence(self) -> None:
        self.lock()
        self.edit("orthanc/tests/test_x.py", '@pytest.mark.verifies("VER-007.1")\ndef test_first', "def test_first")
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("test_first (for VER-007.1) is gone", out)

    def test_changed_evidence(self) -> None:
        self.lock()
        self.edit("orthanc/tests/test_x.py", "def test_first():\n    assert True", "def test_first():\n    pass")
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("test_first changed", out)

    def test_changed_wording(self) -> None:
        self.lock()
        self.edit("verification/VER-007/README.md", "The first thing works.",
                  "The first thing mostly works.")
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("wording of VER-007.1 changed", out)

    def test_rewrapping_is_not_a_change(self) -> None:
        self.lock()
        self.edit("verification/VER-007/README.md", "The second thing\nworks too.",
                  "The second thing works too.")
        self.assertEqual(self.check()[0], 0)

    def test_item_outside_its_folder(self) -> None:
        self.lock()
        self.write("verification/VER-008.md", ITEM.replace("VER-007", "VER-008"))
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("move this file to verification/VER-008/README.md", out)

    def test_folder_without_item(self) -> None:
        self.lock()
        self.write("verification/VER-008/matrix.csv", "a,b\n")
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("the item itself goes in verification/VER-008/README.md", out)

    def test_other_top_level_files_are_not_items(self) -> None:
        self.write("verification/README.md", "# Verification\n")
        self.write("verification/TEMPLATE.md", "# VER-NNN: Template\n")
        self.lock()
        self.assertEqual(self.check()[0], 0)

    def test_skipped_evidence(self) -> None:
        self.lock()
        cases = [c if c[1] != "test_both[2]" else (c[0], c[1], "skipped") for c in ALL_PASS]
        code, out = self.check(*cases)
        self.assertEqual(code, 1)
        self.assertIn("test_both (for VER-007.1, VER-007.2) was skipped", out)

    def test_failed_evidence(self) -> None:
        self.lock()
        cases = [c if c[1] != "test_first" else (c[0], c[1], "failed") for c in ALL_PASS]
        code, out = self.check(*cases)
        self.assertEqual(code, 1)
        self.assertIn("test_first (for VER-007.1) failed", out)

    def test_evidence_that_did_not_run(self) -> None:
        self.lock()
        code, out = self.check(*[c for c in ALL_PASS if "TestGroup" not in c[0]])
        self.assertEqual(code, 1)
        self.assertIn("TestGroup::test_in_class (for VER-007.2) did not run", out)

    def test_same_name_in_another_module_does_not_count(self) -> None:
        self.lock()
        cases = [("tests.other", "test_first", "passed")] + [c for c in ALL_PASS if c[1] != "test_first"]
        code, out = self.check(*cases)
        self.assertEqual(code, 1)
        self.assertIn("test_first (for VER-007.1) did not run", out)

    def test_results_from_several_files_are_all_kept(self) -> None:
        self.lock()
        first = self.write("first.xml", junit(ALL_PASS))
        second = self.write("second.xml", junit([("tests.test_x", "test_first", "failed")]))
        code, out = self.run_cmd("check", "--results", str(first), "--results", str(second))
        self.assertEqual(code, 1)
        self.assertIn("test_first (for VER-007.1) failed", out)

    def test_output_has_the_report_and_the_problems(self) -> None:
        self.lock()
        results = self.write("results.xml", junit([c for c in ALL_PASS if c[1] != "test_first"]))
        code, _ = self.run_cmd("check", "--results", str(results), "--output",
                               str(self.root / "out/report.md"))
        self.assertEqual(code, 1)
        text = self.read("out/report.md")
        self.assertIn("# Verification report", text)
        self.assertIn("**To fix:**", text)
        self.assertIn("test_first (for VER-007.1) did not run", text)

    def test_jest_results(self) -> None:
        self.write("viewer/src/x.test.tsx", JS_TEST)
        self.lock()
        jest = {"testResults": [{"name": str(self.root / "viewer/src/x.test.tsx"), "assertionResults": [
            {"title": "submits the result on screen [VER-007.2]", "status": "passed"},
            {"title": "a long title that Prettier wraps onto its own line [VER-007.1]", "status": "pending"},
        ]}]}
        results = self.write("jest.json", json.dumps(jest))
        pytest_results = self.write("results.xml", junit(ALL_PASS))
        code, out = self.run_cmd("check", "--results", str(results), "--results", str(pytest_results))
        self.assertEqual(code, 1)
        self.assertIn("wraps onto its own line [VER-007.1] (for VER-007.1) was skipped", out)
        self.assertNotIn("submits the result on screen", out)


class Cases(Repo):
    """A parametrized test proves its checks only if every one of its cases ran and passed,
    however a case was left out (-k, pytest.toml, a hook in a conftest.py)."""

    def listed_test(self, name: str) -> dict:
        tests = json.loads(self.read("verification/evidence.json"))["tests"]
        return tests[f"orthanc/tests/test_x.py::{name}"]

    def test_lock_records_them_from_the_results(self) -> None:
        self.lock()
        self.assertEqual(self.listed_test("test_both")["cases"], ["1", "2"])
        self.assertNotIn("cases", self.listed_test("test_first"))

    def test_a_case_that_did_not_run(self) -> None:
        self.lock()
        without_2 = [c for c in ALL_PASS if c[1] != "test_both[2]"]
        code, out = self.check(*without_2)
        self.assertEqual(code, 1)
        self.assertIn("test_both (for VER-007.1, VER-007.2) did not run (1 of 2 cases: [2])", out)
        rep = self.report("--results", str(self.write("results.xml", junit(without_2))))
        self.assertIn("`orthanc/tests/test_x.py::test_both` (not run: 1 of 2 cases: [2])", rep)

    def test_a_failed_case(self) -> None:
        self.lock()
        cases = [c if c[1] != "test_both[1]" else (c[0], c[1], "failed") for c in ALL_PASS]
        code, out = self.check(*cases)
        self.assertEqual(code, 1)
        self.assertIn("test_both (for VER-007.1, VER-007.2) failed (1 of 2 cases: [1])", out)

    def test_a_case_not_on_the_list(self) -> None:
        self.lock()
        code, out = self.check(*ALL_PASS, ("tests.test_x", "test_both[3]", "passed"))
        self.assertEqual(code, 1)
        self.assertIn("test_both ran cases that are not on the evidence list: [3]", out)

    def test_lock_needs_results_for_a_changed_test(self) -> None:
        self.lock()
        self.edit("orthanc/tests/test_x.py", "[1, 2]", "[1, 2, 3]")
        code, out = self.run_cmd("lock")
        self.assertEqual(code, 1)
        self.assertIn("test_both is new or changed, or its file or fixtures are: run the tests, "
                      "then `python3 .github/scripts/verification.py lock --results", out)
        self.assertIn("nothing was changed", out)
        results = self.write("r.xml", junit([*ALL_PASS, ("tests.test_x", "test_both[3]", "passed")]))
        code, out = self.run_cmd("lock", "--results", str(results))
        self.assertEqual(code, 0, out)
        self.assertIn("test_both: 3 cases now, 2 cases before.", out)
        self.assertEqual(self.listed_test("test_both")["cases"], ["1", "2", "3"])

    def test_lock_keeps_the_cases_of_unchanged_tests(self) -> None:
        self.lock()
        self.write("verification/VER-008/README.md", VER_008)
        code, out = self.run_cmd("lock")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.listed_test("test_both")["cases"], ["1", "2"])
        self.assertEqual(self.check(*ALL_PASS)[0], 0)

    def test_lock_needs_results_after_a_fixture_change(self) -> None:
        self.lock()
        self.write("orthanc/tests/conftest.py", "import pytest\n")
        code, out = self.run_cmd("lock")
        self.assertEqual(code, 1)
        self.assertIn("test_both is new or changed, or its file or fixtures are", out)

    def test_a_case_whose_id_pytest_hides(self) -> None:
        # pytest.param(1, id=pytest.HIDDEN_PARAM) next to a named case: test_both and
        # test_both[2]. Both are recorded, and both must run.
        self.edit("orthanc/tests/test_x.py", "[1, 2])",
                  "[pytest.param(1, id=pytest.HIDDEN_PARAM), 2])")
        complete = [c for c in ALL_PASS if c[1] != "test_both[1]"] + [
            ("tests.test_x", "test_both", "passed")]
        self.lock("--results", str(self.write("r.xml", junit(complete))))
        self.assertEqual(self.listed_test("test_both")["cases"], [None, "2"])
        self.assertEqual(self.check(*complete)[0], 0)
        code, out = self.check(*[c for c in complete if c[1] != "test_both"])
        self.assertEqual(code, 1)
        self.assertIn("test_both (for VER-007.1, VER-007.2) did not run (1 of 2 cases: "
                      "(without parameters))", out)

    def test_an_empty_parameter_id_is_a_case(self) -> None:
        self.edit("orthanc/tests/test_x.py", '[1, 2])', '[1, 2], ids=["", "x"])')
        complete = [c for c in ALL_PASS if "test_both" not in c[1]] + [
            ("tests.test_x", "test_both[]", "passed"), ("tests.test_x", "test_both[x]", "passed")]
        self.lock("--results", str(self.write("r.xml", junit(complete))))
        self.assertEqual(self.listed_test("test_both")["cases"], ["", "x"])
        self.assertEqual(self.check(*complete)[0], 0)
        code, out = self.check(*[c for c in complete if c[1] != "test_both[]"])
        self.assertEqual(code, 1)
        self.assertIn("test_both (for VER-007.1, VER-007.2) did not run (1 of 2 cases: [])", out)

    def test_a_test_missing_from_the_results_given_to_lock(self) -> None:
        results = self.write("r.xml", junit([c for c in ALL_PASS if c[1] != "test_first"]))
        code, out = self.run_cmd("lock", "--results", str(results))
        self.assertEqual(code, 1)
        self.assertIn("test_first is not in the test results given", out)


class ResultsOfFiles(Repo):
    """A result counts for the test whose file and node ID pytest recorded with it, never
    for another test that its dotted classname could also fit."""

    def test_a_method_of_a_nested_class(self) -> None:
        self.write("orthanc/tests/test_n.py", 'import pytest\n\n\nclass TestOuter:\n'
                   '    class TestInner:\n        @pytest.mark.verifies("VER-007.2")\n'
                   '        def test_n(self):\n            pass\n')
        nested = ("tests.test_n.TestOuter.TestInner", "test_n", "passed")
        self.lock("--results", str(self.write("r.xml", junit([*ALL_PASS, nested]))))
        self.assertEqual(self.check(*ALL_PASS, nested)[0], 0)
        code, out = self.check(*ALL_PASS, ("tests.test_n.TestInner", "test_n", "passed"))
        self.assertEqual(code, 1)
        self.assertIn("test_n.py::TestOuter::TestInner::test_n (for VER-007.2) did not run", out)

    def test_the_same_module_path_in_another_folder(self) -> None:
        # tests.test_x fits orthanc/tests/test_x.py and tests/test_x.py alike.
        self.write("tests/test_x.py", PY_TEST)
        top = [("tests/test_x.py" + ("::TestGroup" if "TestGroup" in c[0] else ""), c[1], c[2])
               for c in ALL_PASS]
        self.lock("--results", str(self.write("all.xml", junit([*ALL_PASS, *top]))))
        self.assertEqual(self.check(*ALL_PASS, *top)[0], 0)
        code, out = self.check(*ALL_PASS)
        self.assertEqual(code, 1)
        self.assertIn("The evidence test tests/test_x.py::test_first (for VER-007.1) did not run",
                      out)
        self.assertNotIn("orthanc/tests/test_x.py::test_first (for VER-007.1) did not run", out)

    def test_a_class_is_not_taken_for_a_file(self) -> None:
        # tests.test_c.TestCase_test, test_m: class TestCase_test in tests/test_c.py, which
        # could also be read as the file tests/test_c/TestCase_test.py.
        self.write("orthanc/tests/test_c.py", "class TestCase_test:\n    def test_m(self): pass\n")
        self.write("orthanc/tests/test_c/TestCase_test.py",
                   'import pytest\n\n\n@pytest.mark.verifies("VER-007.2")\ndef test_m(): pass\n')
        evidence = ("orthanc/tests/test_c/TestCase_test.py", "test_m", "passed")
        self.lock("--results", str(self.write("r.xml", junit([*ALL_PASS, evidence]))))
        code, out = self.check(*ALL_PASS, ("tests.test_c.TestCase_test", "test_m", "passed"))
        self.assertEqual(code, 1)
        self.assertIn("test_c/TestCase_test.py::test_m (for VER-007.2) did not run", out)

    def test_results_that_do_not_record_which_test_ran(self) -> None:
        self.lock()
        bare = "".join(f'<testcase classname="{c}" name="{n}"/>' for c, n, _ in ALL_PASS)
        # Recorded, but not as JSON: as an older hook did, open to pytest's rewriting.
        raw = junit(ALL_PASS).replace("value='\"", "value='").replace("\"'/>", "'/>")
        self.assertIn("value='/", raw)
        # The file and node ID only, not which code ran.
        partly = junit(ALL_PASS).replace("verification_source", "other")
        for text in (f"<testsuites><testsuite>{bare}</testsuite></testsuites>", raw, partly):
            results = self.write("results.xml", text)
            code, out = self.run_cmd("check", "--results", str(results))
            self.assertEqual(code, 1)
            self.assertIn("results.xml: its tests do not record which test ran, so none of them "
                          "counts as evidence", out)

    def test_a_jest_result_of_another_checkout(self) -> None:
        self.write("viewer/src/x.test.tsx", JS_TEST)
        self.lock()
        other = self.root.parent / "copy/viewer/src/x.test.tsx"
        jest = {"testResults": [{"name": str(other), "assertionResults": [
            {"title": "submits the result on screen [VER-007.2]", "status": "passed"},
            {"title": "a long title that Prettier wraps onto its own line [VER-007.1]",
             "status": "passed"}]}]}
        code, out = self.run_cmd("check", "--results", str(self.write("jest.json", json.dumps(jest))),
                                 "--results", str(self.write("results.xml", junit(ALL_PASS))))
        self.assertEqual(code, 1)
        self.assertIn("viewer/src/x.test.tsx::submits the result on screen [VER-007.2] (for "
                      "VER-007.2) did not run", out)

    def test_a_results_file_that_cannot_be_read(self) -> None:
        self.lock()
        results = self.root.parent / "results.xml"  # outside the repository, which is read
        results.write_text(junit(ALL_PASS))
        report = self.root.parent / "report.md"
        is_file = Path.is_file

        def denied(path: Path) -> bool:  # like a file in a folder the job cannot read
            if path == Path(results):
                raise PermissionError("denied")
            return is_file(path)

        for patch in (mock.patch.object(v.Results, "load", side_effect=PermissionError("denied")),
                      mock.patch.object(v.Path, "is_file", autospec=True, side_effect=denied)):
            with patch:
                code, out = self.run_cmd("check", "--results", str(results), "--output",
                                         str(report))
            self.assertEqual(code, 1)
            self.assertIn("results.xml: cannot be read (denied)", out)
            self.assertIn("**The check failed:**", report.read_text())


class OtherCode(Repo):
    """A result counts only if the code that ran is the evidence test's: pytest runs the
    last function of a name, and tests that the script does not find."""

    def line(self, text: str) -> int:
        """The line of the last occurrence of a text in the test file."""
        lines = self.read("orthanc/tests/test_x.py").splitlines()
        return max(n for n, ln in enumerate(lines, 1) if text in ln)

    def append(self, text: str) -> None:
        self.write("orthanc/tests/test_x.py", PY_TEST + "\n\n" + text)

    def assert_refused(self, results: str, *messages: str) -> None:
        """Neither lock nor check accepts the results, and lock writes nothing."""
        before = self.read("verification/evidence.json")
        file = str(self.write("results.xml", results))
        for command in ("lock", "check"):
            code, out = self.run_cmd(command, "--results", file)
            self.assertEqual(code, 1, command)
            for message in messages:
                self.assertIn(message, out)
        self.assertEqual(self.read("verification/evidence.json"), before)

    def test_a_later_function_of_the_same_name(self) -> None:
        self.lock()
        self.append("def test_first():\n    pass\n")
        line = self.line("def test_first")
        self.assert_refused(
            junit(ALL_PASS, {"test_first": ([], line)}),
            "test_x.py::test_first is at orthanc/tests/test_x.py:4 and carries VER-007.1, but "
            f"what ran under its name is at orthanc/tests/test_x.py:{line} and carries no check ID")
        # Reported once, and not also as a test that did not run. The report agrees.
        code, out = self.run_cmd("check", "--results", str(self.root / "results.xml"))
        self.assertNotIn("did not run", out)
        self.assertIn("test_x.py::test_first` (not run)",
                      self.report("--results", str(self.root / "results.xml")))

    def test_a_later_function_with_the_same_name_and_check_id(self) -> None:
        self.lock()
        self.append('if True:\n    @pytest.mark.verifies("VER-007.1")\n    def test_first():\n'
                    "        pass\n")
        line = self.line("pytest.mark.verifies")
        self.assert_refused(junit(ALL_PASS, {"test_first": (["VER-007.1"], line)}),
                            f"is at orthanc/tests/test_x.py:{line} and carries VER-007.1, so")

    def test_a_test_with_a_check_id_that_is_not_found(self) -> None:
        self.lock()
        self.append('if True:\n    @pytest.mark.verifies("VER-007.2")\n    def test_in_if():\n'
                    "        pass\n")
        self.assert_refused(
            junit([*ALL_PASS, ("tests.test_x", "test_in_if", "passed")],
                  {"test_in_if": (["VER-007.2"], self.line("pytest.mark.verifies"))}),
            "pytest ran orthanc/tests/test_x.py::test_in_if", "which carries VER-007.2, but it is "
            "not found in the code")

    def test_a_check_id_on_one_case(self) -> None:
        self.lock()
        self.edit("orthanc/tests/test_x.py", "[1, 2]",
                  '[1, pytest.param(2, marks=pytest.mark.verifies("VER-007.3"))]')
        ids = ["VER-007.1", "VER-007.2", "VER-007.3"]
        self.assert_refused(junit(ALL_PASS, {"test_both[2]": (ids, 9)}),
                            "carries VER-007.1, VER-007.2, VER-007.3, so", "not on one of its cases")

    def test_a_decorator_without_functools_wraps(self) -> None:
        # pytest then sees the decorator's inner function, not the test: refused, saying why.
        self.lock()
        self.edit("orthanc/tests/test_x.py", "import pytest\n", "import pytest\n\n\n"
                  "def deco(f):\n    def inner():\n        f()\n    return inner\n")
        self.edit("orthanc/tests/test_x.py", "def test_first", "@deco\ndef test_first")
        self.assert_refused(junit(ALL_PASS, {"test_first": (["VER-007.1"], self.line("def inner"))}),
                            "use functools.wraps in decorators of your own")

    def test_results_from_before_the_file_changed(self) -> None:
        self.lock()
        results = junit(ALL_PASS)
        self.edit("orthanc/tests/test_x.py", "import pytest\n", "import os\nimport pytest\n")
        self.assert_refused(results, "If the file changed after the tests ran, run them again.")
        self.lock()  # with new results
        self.assertEqual(self.check(*ALL_PASS)[0], 0)


class EmptyItems(Repo):
    def test_a_missing_items_folder_is_an_error(self) -> None:
        # Also when all tests passed: without items, nothing says which must.
        self.lock()
        results = str(self.write("results.xml", junit(ALL_PASS)))
        self.assertEqual(self.run_cmd("check", "--results", results)[0], 0)
        shutil.rmtree(self.root / "verification")
        for argv in (["check"], ["check", "--results", results], ["lock"]):
            code, out = self.run_cmd(*argv)
            self.assertEqual(code, 1, argv)
            self.assertIn("error: verification/: no such folder", out)
        code, out = self.run_cmd("check", "--items", "elsewhere", "--results", results)
        self.assertEqual(code, 1)
        self.assertIn("error: --items elsewhere: no such folder", out)

    def test_an_items_folder_without_items_is_an_error(self) -> None:
        shutil.rmtree(self.root / "verification/VER-007")
        code, out = self.run_cmd("check")
        self.assertEqual(code, 1)
        self.assertIn("verification/: no verification items in this folder", out)
        empty = self.root.parent / "empty"
        empty.mkdir()
        code, out = self.run_cmd("check", "--items", str(empty))
        self.assertEqual(code, 1)
        self.assertIn("no verification items in this folder", out)


class Report(Repo):
    def test_plan_and_report(self) -> None:
        self.lock()
        plan = self.report()
        self.assertIn("# Verification plan", plan)
        self.assertIn("| VER-007.1 | The first thing works. |", plan)
        self.assertIn("| planned |", plan)
        results = self.write("results.xml", junit(ALL_PASS))
        rep = self.report("--results", str(results))
        self.assertIn("# Verification report", rep)
        self.assertIn("2 of 2 passed", rep)

    def test_a_check_passes_only_if_all_its_tests_passed(self) -> None:
        # VER-007.1 has test_first and test_both; test_both's outcomes alone must not do.
        self.lock()
        results = self.write("results.xml", junit([c for c in ALL_PASS if c[1] != "test_first"]))
        rep = self.report("--results", str(results))
        self.assertIn("| not run |", rep)
        self.assertIn("`orthanc/tests/test_x.py::test_first` (not run)<br>"
                      "`orthanc/tests/test_x.py::test_both` (passed)", rep)
        self.assertIn("**Result:** 1 of 3 evidence tests of this repository did not pass", rep)
        self.assertIn("| 1 of 2 passed |", rep)
        results = self.write("results.xml", junit(ALL_PASS))
        rep = self.report("--results", str(results))
        self.assertIn("**Result:** all 3 evidence tests of this repository passed.", rep)

    def test_lists_the_problems_found(self) -> None:
        self.lock()
        self.edit("orthanc/tests/test_x.py", "assert True\n", "assert 1\n")
        rep = self.report("--results", str(self.write("results.xml", junit(ALL_PASS))))
        self.assertIn("**To fix:**", rep)
        self.assertIn("orthanc/tests/test_x.py::test_first changed", rep)
        # Said before the result, which is about the tests only.
        self.assertLess(rep.index("**The check failed:** 1 problem,"), rep.index("**Result:**"))

    def test_without_results_it_says_so(self) -> None:
        self.lock()
        (self.root.parent / "report.md").write_text("an old report\n")
        rep = self.report("--results", str(self.root / "missing.xml"))
        self.assertIn("**The check failed:** 1 problem, listed under **To fix**", rep)
        self.assertIn("No test results at", rep)
        self.assertIn("`orthanc/tests/test_x.py::test_first` (not run)", rep)

    def test_unreadable_results(self) -> None:
        self.lock()
        for text in ("<testsuites><testsuite>", "[]", "not results"):
            code, out = self.run_cmd("check", "--results", str(self.write("results.xml", text)))
            self.assertEqual(code, 1)
            self.assertIn("not JUnit XML or Jest JSON test results", out)

    def test_counts_checks_without_evidence(self) -> None:
        self.write("verification/VER-008/README.md", VER_008)
        self.lock()
        plan = self.report()
        self.assertIn("1 of 3 checks have no evidence yet.", plan)

    def test_links_to_the_tested_code_in_github_actions(self) -> None:
        self.lock()
        plan = self.report()
        self.assertIn("| `orthanc/tests/test_x.py::test_first`<br>", plan)
        self.env = {"GITHUB_REPOSITORY": "org/platform", "GITHUB_SHA": "abc123"}
        plan = self.report()
        self.assertIn("[`orthanc/tests/test_x.py::test_first`](https://github.com/org/platform/"
                      "blob/abc123/orthanc/tests/test_x.py#L4)", plan)


LOCKED_ITEM = ITEM.replace(
    "The first thing works.\n",
    "The first thing works.\n\n**Evidence:**\n\n"
    "- [test_first](../../orthanc/tests/test_x.py#L4) in `test_x.py`\n"
    "- [test_both](../../orthanc/tests/test_x.py#L9) in `test_x.py`\n",
).replace(
    "works too.\n",
    "works too.\n\n**Evidence:**\n\n"
    "- [test_both](../../orthanc/tests/test_x.py#L9) in `test_x.py`\n"
    "- [TestGroup::test_in_class](../../orthanc/tests/test_x.py#L16) in `test_x.py`\n",
)

VER_008 = ("# VER-008: Another\n\n- **Requirements:** FR-AB-003\n- **Hazards:** none\n\n"
           "## Acceptance criterion\n\nIt works.\n\n## Checks\n\n### VER-008.1\n\nIt works.\n")


class EvidenceUnderChecks(Repo):
    ITEM_FILE = "verification/VER-007/README.md"

    def test_lock_writes_it_under_each_check(self) -> None:
        self.lock()
        self.assertEqual(self.read(self.ITEM_FILE), LOCKED_ITEM)
        self.lock()
        self.assertEqual(self.read(self.ITEM_FILE), LOCKED_ITEM)
        self.assertEqual(self.check()[0], 0)

    def test_it_is_not_part_of_the_check(self) -> None:
        item, errors = v.parse_item(LOCKED_ITEM, self.ITEM_FILE)
        self.assertEqual(errors, [])
        self.assertEqual([c.text for c in item.checks],
                         ["The first thing works.", "The second thing\nworks too."])

    def test_lock_replaces_it_where_it_is(self) -> None:
        old = LOCKED_ITEM.replace("- [TestGroup::test_in_class]", "- [old row]")
        self.write(self.ITEM_FILE, old + "\n## Later\n\nMore text.\n")
        self.lock()
        self.assertEqual(self.read(self.ITEM_FILE), LOCKED_ITEM + "\n## Later\n\nMore text.\n")

    def test_missing(self) -> None:
        self.lock()
        self.write(self.ITEM_FILE, ITEM)
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("VER-007/README.md: the evidence under VER-007.1, VER-007.2 is missing or "
                      "out of date", out)

    def test_edited_by_hand(self) -> None:
        self.lock()
        self.edit(self.ITEM_FILE, "- [test_first](../../orthanc/tests/test_x.py#L4) in `test_x.py`\n", "")
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("the evidence under VER-007.1 is missing or out of date", out)

    def test_new_evidence_needs_new_rows(self) -> None:
        self.lock()
        self.write("orthanc/tests/test_y.py", '@pytest.mark.verifies("VER-007.2")\ndef test_y(): pass\n')
        evidence = self.read("verification/evidence.json")
        self.lock()
        self.write("verification/evidence.json", evidence)
        self.write(self.ITEM_FILE, LOCKED_ITEM)
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("the evidence under VER-007.2 is missing or out of date", out)

    def test_any_change_to_a_file_with_evidence_needs_lock(self) -> None:
        # Shared data above the tests: it can change what they prove. It also moves them.
        self.lock()
        self.edit("orthanc/tests/test_x.py", "import pytest\n", "import pytest\n\nX = 1\n")
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("orthanc/tests/test_x.py holds evidence tests, and changed outside them", out)
        self.lock()
        self.assertEqual(self.check()[0], 0)
        self.assertIn("test_x.py#L6)", self.read(self.ITEM_FILE))
        tests = json.loads(self.read("verification/evidence.json"))["tests"]
        self.assertEqual(tests["orthanc/tests/test_x.py::test_first"]["line"], 6)

    def test_check_without_evidence(self) -> None:
        self.write("verification/VER-008/README.md", VER_008)
        self.lock()
        self.assertTrue(self.read("verification/VER-008/README.md").endswith(
            "### VER-008.1\n\nIt works.\n\n**Evidence:**\n\n- no evidence yet\n"))
        items = json.loads(self.read("verification/evidence.json"))["items"]
        self.assertEqual(items["VER-008"]["checks"]["VER-008.1"], {"text": "It works.", "tests": []})


class EvidenceList(Repo):
    def listed(self) -> dict:
        return json.loads(self.read("verification/evidence.json"))

    def test_format(self) -> None:
        self.lock()
        listed = self.listed()
        self.assertEqual(listed["repositories"], {
            "odelia-viewer-platform": {"github": "StratifAI-Research/odelia-viewer-platform"}})
        self.assertEqual(listed["items"], {"VER-007": {
            "title": "Example item",
            "source": "verification/VER-007/README.md",
            "requirements": ["FR-AB-001", "FR-AB-002"],
            "hazards": ["HAZ-001"],
            "acceptance_criterion": "Things work.",
            "checks": {
                "VER-007.1": {"text": "The first thing works.", "tests": [
                    "orthanc/tests/test_x.py::test_both", "orthanc/tests/test_x.py::test_first"]},
                "VER-007.2": {"text": "The second thing works too.", "tests": [
                    "orthanc/tests/test_x.py::TestGroup::test_in_class",
                    "orthanc/tests/test_x.py::test_both"]},
            },
        }})
        self.assertEqual(listed["tests"]["orthanc/tests/test_x.py::test_first"], {
            "repository": "odelia-viewer-platform", "path": "orthanc/tests/test_x.py",
            "test": "test_first", "line": 4, "verifies": ["VER-007.1"],
            "fingerprint": listed["tests"]["orthanc/tests/test_x.py::test_first"]["fingerprint"],
        })
        self.assertEqual(listed["tests"]["orthanc/tests/test_x.py::test_both"]["cases"], ["1", "2"])

    def test_every_check_is_listed(self) -> None:
        self.lock()
        self.write("verification/VER-008/README.md", VER_008)
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("VER-008.1 is not on the evidence list", out)
        self.lock()
        self.assertIn("VER-008.1", self.listed()["items"]["VER-008"]["checks"])
        shutil.rmtree(self.root / "verification/VER-008")
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("VER-008.1 is on the evidence list, but in no item", out)

    def test_wording_of_a_check_without_tests(self) -> None:
        self.write("verification/VER-008/README.md", VER_008)
        self.lock()
        self.edit("verification/VER-008/README.md", "### VER-008.1\n\nIt works.", "### VER-008.1\n\nIt runs.")
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("The wording of VER-008.1 changed. Run", out)

    def test_item_details_follow_the_readme(self) -> None:
        self.lock()
        self.edit("verification/VER-007/README.md", "FR-AB-001, FR-AB-002", "FR-AB-001")
        self.edit("verification/VER-007/README.md", "Things work.", "Things work well.")
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("VER-007: its requirements, acceptance criterion changed. Run", out)
        self.lock()
        item = self.listed()["items"]["VER-007"]
        self.assertEqual((item["requirements"], item["acceptance_criterion"]),
                         (["FR-AB-001"], "Things work well."))
        self.assertEqual(self.check()[0], 0)

    def test_edited_by_hand(self) -> None:
        self.lock()
        listed = self.listed()
        listed["items"]["VER-007"]["checks"]["VER-007.2"]["tests"].pop()
        self.write("verification/evidence.json", json.dumps(listed))
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("evidence.json is not what `python3 .github/scripts/verification.py lock` "
                      "writes: was it edited by hand?", out)

    def test_fixtures_of_evidence_tests(self) -> None:
        self.write("orthanc/tests/conftest.py", "import pytest\n")
        self.write("orthanc/other/conftest.py", "import pytest\n")
        self.lock()
        self.assertEqual(sorted(self.listed()["files"]),
                         ["orthanc/tests/conftest.py", "orthanc/tests/test_x.py"])
        self.write("orthanc/other/conftest.py", "import os\n")
        self.assertEqual(self.check()[0], 0)
        self.write("orthanc/tests/conftest.py", "import os\n")
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("orthanc/tests/conftest.py holds fixtures for evidence tests", out)

    def test_older_format(self) -> None:
        self.lock()
        self.write("verification/evidence.json", json.dumps({"checks": {"VER-007.1": "abc"}, "tests": {}}))
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("evidence.json is in another format", out)


class Links(Repo):
    def test_links_to_missing_files(self) -> None:
        self.edit("verification/VER-007/README.md", "Free text is allowed in other sections.",
                  "See [the code](../../orthanc/tests/test_x.py#L4), [the docs](https://x.org/a), "
                  "[below](#checks),\n[gone](../../orthanc/gone.py) and [also gone](missing.md#top)."
                  "\n<!-- [ignored](nowhere.py) -->")
        self.lock()
        code, out = self.check()
        self.assertEqual(code, 1)
        errors = [ln for ln in out.splitlines() if ln.startswith("error:")]
        self.assertEqual(errors, [
            "error: verification/VER-007/README.md: the link ../../orthanc/gone.py points to a "
            "file that does not exist",
            "error: verification/VER-007/README.md: the link missing.md#top points to a file "
            "that does not exist",
        ])


def git(directory: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(directory), "-c", "user.name=t", "-c",
                    "user.email=t@example.invalid", "-c", "commit.gpgsign=false", "-c",
                    "tag.gpgsign=false", "-c", "init.defaultBranch=main", *args],
                   check=True, capture_output=True)


VIEWER_TESTS = {
    "VER-007.2": "odelia-viewer:src/x.test.tsx::submits the result on screen [VER-007.2]",
    "VER-007.1": "odelia-viewer:src/x.test.tsx::a long title that Prettier wraps onto its own "
                 "line [VER-007.1]",
}


def viewer_row(name: str, version: str, line: int) -> str:
    return (f"- odelia-viewer v{version}: [{name}](https://github.com/StratifAI-Research/"
            f"odelia-viewer/blob/v{version}/src/x.test.tsx#L{line}) in `x.test.tsx`")


class OtherRepository(Repo):
    """A clone of odelia-viewer next to the platform, whose JS_TEST is evidence too."""

    def setUp(self) -> None:
        super().setUp()
        self.viewer = self.root.parent / "odelia-viewer"
        (self.viewer / "src").mkdir(parents=True)
        git(self.viewer, "init", "-q")
        self.release("1.2.3", JS_TEST)
        self.pin("1.2.3")

    def release(self, version: str, test_file: str | None = None) -> None:
        if test_file is not None:
            (self.viewer / "src/x.test.tsx").write_text(test_file)
        git(self.viewer, "add", "-A")
        git(self.viewer, "commit", "-q", "--allow-empty", "-m", version)
        git(self.viewer, "tag", "v" + version)

    def pin(self, version: str) -> None:
        self.write("docker-compose.yml", "services:\n  viewer:\n    image: "
                   f"stratifai/odelia-viewer:{version}@sha256:0123\n")

    def listed(self) -> dict:
        return json.loads(self.read("verification/evidence.json"))

    def test_listed_at_the_version_shipped(self) -> None:
        self.lock()
        listed = self.listed()
        commit = subprocess.run(["git", "-C", str(self.viewer), "rev-parse", "v1.2.3"],
                                capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(listed["repositories"]["odelia-viewer"], {
            "github": "StratifAI-Research/odelia-viewer", "version": "v1.2.3", "commit": commit})
        self.assertEqual(listed["tests"][VIEWER_TESTS["VER-007.2"]], {
            "repository": "odelia-viewer", "version": "v1.2.3", "path": "src/x.test.tsx",
            "test": "submits the result on screen [VER-007.2]", "line": 2,
            "url": "https://github.com/StratifAI-Research/odelia-viewer/blob/v1.2.3/src/x.test.tsx#L2",
            "verifies": ["VER-007.2"],
            "fingerprint": listed["tests"][VIEWER_TESTS["VER-007.2"]]["fingerprint"],
        })
        checks = listed["items"]["VER-007"]["checks"]
        self.assertIn(VIEWER_TESTS["VER-007.2"], checks["VER-007.2"]["tests"])
        self.assertIn(VIEWER_TESTS["VER-007.1"], checks["VER-007.1"]["tests"])
        section = self.read("verification/VER-007/README.md")
        self.assertIn("- [TestGroup::test_in_class](../../orthanc/tests/test_x.py#L16) in "
                      f"`test_x.py`\n{viewer_row('submits the result on screen', '1.2.3', 2)}\n",
                      section)
        self.assertIn(viewer_row("a long title that Prettier wraps onto its own line", "1.2.3", 6),
                      section)
        # The viewer's tests are not in the platform's test results: its CI runs them.
        code, out = self.check(*ALL_PASS)
        self.assertEqual(code, 0, out)
        self.assertNotIn("warning", out)

    def test_files_with_other_than_ascii_names(self) -> None:
        (self.viewer / "src/é 😀").mkdir()
        (self.viewer / "src/é 😀/y.test.tsx").write_text(
            "it('shows it [VER-007.2]', () => {\n  expect(1).toBe(1);\n});\n")
        self.release("1.2.4")
        self.pin("1.2.4")
        self.lock()
        self.assertIn("odelia-viewer:src/é 😀/y.test.tsx::shows it [VER-007.2]",
                      self.listed()["tests"])

    def test_read_at_the_tag_not_the_checked_out_branch(self) -> None:
        self.lock()
        (self.viewer / "src/x.test.tsx").write_text(JS_TEST.replace("toBe(1)", "toBe(3)"))
        git(self.viewer, "commit", "-qam", "work in progress")
        self.assertEqual(self.check()[0], 0)

    def test_new_version_with_changed_evidence(self) -> None:
        self.lock()
        self.release("1.3.0", JS_TEST.replace("toBe(1)", "toBe(3)"))
        self.pin("1.3.0")
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn(f"{VIEWER_TESTS['VER-007.2']} changed", out)
        self.lock()
        self.assertEqual(self.check()[0], 0)
        self.assertIn(viewer_row("submits the result on screen", "1.3.0", 2),
                      self.read("verification/VER-007/README.md"))

    def test_new_version_with_the_same_evidence(self) -> None:
        self.lock()
        self.release("1.3.0")
        self.pin("1.3.0")
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("lists the evidence of odelia-viewer v1.2.3, but this repository ships "
                      "v1.3.0", out)
        self.lock()
        self.assertEqual(self.check()[0], 0)
        self.assertIn(viewer_row("submits the result on screen", "1.3.0", 2),
                      self.read("verification/VER-007/README.md"))

    def test_new_evidence_in_a_new_version(self) -> None:
        self.lock()
        self.release("1.3.0", JS_TEST + "\nit('also proves it [VER-007.2]', () => {\n});\n")
        self.pin("1.3.0")
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("odelia-viewer:src/x.test.tsx::also proves it [VER-007.2] is marked as "
                      "evidence for VER-007.2 but is not on the evidence list", out)

    def test_unknown_check_id(self) -> None:
        self.release("1.3.0", JS_TEST.replace("[VER-007.2]", "[VER-007.9]"))
        self.pin("1.3.0")
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn("names VER-007.9, which is not a check", out)

    def test_tag_not_fetched(self) -> None:
        self.pin("2.0.0")
        code, out = self.check()
        self.assertEqual(code, 1)
        self.assertIn(f"{self.viewer} has no tag v2.0.0", out)
        self.assertIn(f"git -C {self.viewer} fetch --tags", out)

    def test_not_found_keeps_its_evidence(self) -> None:
        self.lock()
        listed, section = self.listed(), self.read("verification/VER-007/README.md")
        shutil.move(self.viewer, self.root.parent / "elsewhere")
        code, out = self.check()
        self.assertEqual(code, 0, out)
        self.assertIn("odelia-viewer's evidence tests are not checked", out)
        self.edit("orthanc/tests/test_x.py", "import pytest\n", "import pytest\n\nX = 1\n")
        self.lock()
        now = self.listed()
        self.assertEqual(now["repositories"], listed["repositories"])
        self.assertEqual({k: e for k, e in now["tests"].items() if k.startswith("odelia-viewer:")},
                         {k: e for k, e in listed["tests"].items() if k.startswith("odelia-viewer:")})
        self.assertEqual(self.read("verification/VER-007/README.md"),
                         section.replace("test_x.py#L", "test_x.py#L@").replace("#L@4)", "#L6)")
                         .replace("#L@9)", "#L11)").replace("#L@16)", "#L18)"))

    def test_clone_somewhere_else(self) -> None:
        self.lock()
        elsewhere = self.root.parent / "elsewhere"
        shutil.move(self.viewer, elsewhere)
        code, out = self.run_cmd("check", "--repo", f"odelia-viewer={elsewhere}")
        self.assertEqual(code, 0, out)
        self.assertNotIn("warning", out)
        code, out = self.run_cmd("check", "--repo", f"odelia-viewer={self.viewer}")
        self.assertEqual(code, 1)
        self.assertIn("not a git clone", out)
        code, out = self.run_cmd("check", "--repo", f"viewer={elsewhere}")
        self.assertEqual(code, 1)
        self.assertIn("expected NAME=DIR, with NAME one of odelia-viewer", out)

    def test_report(self) -> None:
        self.edit("orthanc/tests/test_x.py", '    @pytest.mark.verifies("VER-007.2")\n', "")
        self.edit("orthanc/tests/test_x.py", '"VER-007.1", "VER-007.2"', '"VER-007.1"')
        self.lock()
        results = self.write("results.xml", junit(ALL_PASS))
        rep = self.report("--results", str(results))
        self.assertIn("Tests in odelia-viewer v1.2.3 (the version this one ships) run in that "
                      "repository's own CI.", rep)
        self.assertIn("odelia-viewer v1.2.3: [`src/x.test.tsx::submits the result on screen "
                      "[VER-007.2]`](https://github.com/StratifAI-Research/odelia-viewer/blob/"
                      "v1.2.3/src/x.test.tsx#L2) | in odelia-viewer v1.2.3 |", rep)
        self.assertIn("| 1 of 2 passed, 1 with tests in odelia-viewer v1.2.3 |", rep)


class ElsewhereItems(Repo):
    """odelia-viewer: no items and no evidence list; the platform's items are fetched."""

    def setUp(self) -> None:
        super().setUp()
        self.items = self.root.parent / "platform-items"
        shutil.move(self.root / "verification", self.items)

    def test_check_needs_no_list(self) -> None:
        results = self.write("results.xml", junit(ALL_PASS))
        code, out = self.run_cmd("check", "--items", str(self.items), "--results", str(results))
        self.assertEqual(code, 0, out)
        self.assertFalse((self.root / "verification").exists())

    def test_check_finds_unknown_ids_and_failures(self) -> None:
        self.edit("orthanc/tests/test_x.py", '"VER-007.1")\ndef test_first', '"VER-007.9")\ndef test_first')
        cases = [c if c[1] != "test_in_class" else (c[0], c[1], "failed") for c in ALL_PASS]
        results = self.write("results.xml", junit(cases))
        code, out = self.run_cmd("check", "--items", str(self.items), "--results", str(results))
        self.assertEqual(code, 1)
        self.assertIn("names VER-007.9, which is not a check", out)
        self.assertIn("TestGroup::test_in_class (for VER-007.2) failed", out)

    def test_platform_script_checks_another_repository(self) -> None:
        viewer = self.root.parent / "viewer"
        (viewer / "src").mkdir(parents=True)
        (viewer / "src/x.test.tsx").write_text(JS_TEST)
        jest = {"testResults": [{"name": str(viewer / "src/x.test.tsx"), "assertionResults": [
            {"title": "submits the result on screen [VER-007.2]", "status": "passed"},
            {"title": "a long title that Prettier wraps onto its own line [VER-007.1]",
             "status": "failed"},
        ]}]}
        results = self.write("jest.json", json.dumps(jest))
        code, out = self.run_cmd("check", "--root", str(viewer), "--items", str(self.items),
                                 "--results", str(results))
        self.assertEqual(code, 1)
        self.assertIn("src/x.test.tsx::a long title that Prettier wraps onto its own line "
                      "[VER-007.1] (for VER-007.1) failed", out)
        self.assertNotIn("orthanc/tests/test_x.py", out)

    def test_lock_refuses(self) -> None:
        code, out = self.run_cmd("lock")
        self.assertEqual(code, 1)
        self.assertIn("run lock there", out)


if __name__ == "__main__":
    unittest.main()

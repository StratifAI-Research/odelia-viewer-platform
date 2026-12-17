#!/usr/bin/env python3
"""Verification evidence: what we must prove, the tests that prove it, and a report.

Verification items live in odelia-viewer-platform, one folder per item:
verification/VER-NNN/README.md, next to any other files the item needs. An item's
checks (VER-NNN.N) are short statements a test can prove. A test is evidence for a check
when it carries the check's ID:

    Python  @pytest.mark.verifies("VER-042.1")
    Jest    it('submits the result on screen [VER-042.4]', ...)

The items' READMEs are the source. `lock` writes verification/evidence.json from them and
the tests: every item and check, every such test with where to find it and a
fingerprint of its code, and a fingerprint of each file with evidence tests and of the
conftest.py files it uses. For a parametrized Python test it also records its cases, from
test results, and `check` requires every one of them to pass: one passing case does not
prove the others. It also writes the tests under each check in the READMEs.
CODEOWNERS covers verification/, so adding, changing or removing evidence needs a code
owner's approval: `check` fails until both match the items and the code, and updating
them is a change to verification/.

The list also holds odelia-viewer's evidence tests, at the viewer version the platform
ships (docker-compose.yml). They are read from a clone of odelia-viewer next to this
repository (../odelia-viewer) at that version's tag, whatever branch it has checked out.

odelia-viewer's CI runs this file from a checkout of the platform (with --root and
--items), to check that the viewer's evidence tests pass and name existing checks; there
is one copy. Standard library only, so CI runs it with the runner's python3.

    check [--results FILE ...] [--items DIR] [--repo NAME=DIR ...] [--root DIR] [--output FILE]
        items are well formed, marked tests name existing checks and match the evidence
        list; with test results (JUnit XML or Jest JSON), every test here ran and passed.
        A pytest result counts only for the test it recorded (orthanc/tests/conftest.py
        makes it record each test's file, node ID, check IDs and where its code starts),
        a Jest result only for the file it names
        --output writes the verification report (with results) or plan (without), with
        any problems found, as Markdown
    lock [--results FILE ...] [--repo NAME=DIR ...]
        rewrite verification/evidence.json from the code, after a reviewed change, and
        the evidence under each check in the items: its tests, with links to their code.
        A new or changed Python evidence test needs the JUnit XML of a run, for its cases
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import textwrap
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ITEMS = "verification"
ITEM_FILE = "README.md"  # verification/VER-NNN/README.md
EVIDENCE = "verification/evidence.json"
LOCK = "python3 .github/scripts/verification.py lock"
VERSION_FILES = ("VERSION_ODELIA", "VERSION")

CHECK_ID = re.compile(r"^VER-\d{3}\.\d+$")
COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)  # guidance for authors, not part of an item
TITLE = re.compile(r"^# (VER-\d{3}): (\S.*)$")
FIELD = re.compile(r"^- \*\*([A-Za-z ]+):\*\*(.*)$")
CHECK_HEADING = re.compile(r"^### (\S+)\s*$")
REQUIREMENT = re.compile(r"^[A-Za-z]+(?:-[A-Za-z]+)*-\d{3}$")
HAZARD = re.compile(r"^HAZ-\d{3}$")
NO_HAZARD = "none"

# Jest: a check ID in square brackets at the end of a test's title, e.g.
# it('submits the result on screen [VER-042.4]', ...). Several: [VER-042.4, VER-013.2].
JS_TEST_FILE = re.compile(r"\.(?:test|spec)\.[cm]?[jt]sx?$")
JS_TAG = re.compile(r"\[(VER-\d{3}\.\d+(?:\s*,\s*VER-\d{3}\.\d+)*)\]")
# A backslash only as the start of an escape: if it could also match on its own, a line
# with an unclosed string of many escapes would take exponential time.
JS_STRING = re.compile(r"""(['"`])((?:\\.|(?!\1)[^\\])*?)\1""")
JS_CALL = re.compile(r"^(\s*)(it|test|xit|xtest|describe)\b(?:\.\w+)*\s*\(")
JS_TAG_LIKE = re.compile(r"\[\s*VER-[^\]\n]*\]", re.IGNORECASE)  # to catch malformed tags



@dataclass(frozen=True)
class OtherRepo:
    """A repository whose tests are evidence here, at the version this one ships."""

    slug: str  # owner/name on GitHub
    pin_file: str  # the file here that pins the version shipped
    pin: str  # a pattern for that version in it; its git tag is "v" + the version


OTHER_REPOS = {
    "odelia-viewer": OtherRepo("StratifAI-Research/odelia-viewer", "docker-compose.yml",
                               r"stratifai/odelia-viewer:(\d+\.\d+\.\d+)"),
}

# The repository with the items and the evidence list.
HOME_REPO = "odelia-viewer-platform"
HOME_SLUG = "StratifAI-Research/odelia-viewer-platform"

# Under each check's text, `lock` lists the tests that prove it, with links to their
# code: from this line to the next check. That part is not the check's wording.
EVIDENCE_LABEL = "**Evidence:**"
OTHER_ROW = re.compile(r"^- ([\w.-]+) v[\w.-]+: \[")
LINK = re.compile(r"\]\(([^)\s]+)[^)]*\)")
URL_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


@dataclass
class Check:
    id: str
    text: str


@dataclass
class Item:
    id: str
    title: str
    path: str
    requirements: list[str]
    hazards: list[str]
    criterion: str
    checks: list[Check]


@dataclass
class Evidence:
    """A test that carries one or more check IDs."""

    id: str  # path::Class::function (Python) or path::title (Jest); in another repository,
    #          prefixed with its name: odelia-viewer:path::title
    path: str
    name: str
    checks: list[str]
    fingerprint: str
    kind: str  # "python" or "jest"
    line: int = 0  # where the test starts: its first decorator, or the it()/test() call
    repo: str = ""  # another repository's name, or "" for this one
    ref: str = ""  # in another repository, the tag it was read at
    # A Python test here: the cases it runs, by their parameters ("x-1" of test_a[x-1],
    # "" of test_a[], None of a case whose ID pytest hides: test_a), as recorded by lock
    # from test results; [] if it is not parametrized; None if not known.
    cases: list[str | None] | None = None


@dataclass
class Found:
    items: list[Item] = field(default_factory=list)
    items_local: bool = True
    tests: list[Evidence] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing: set[str] = field(default_factory=set)  # other repositories not found: not checked
    files: dict[str, str] = field(default_factory=dict)  # files with evidence tests: fingerprint
    repos: dict[str, dict] = field(default_factory=dict)  # other repositories read: version

    @property
    def checks(self) -> dict[str, Check]:
        return {c.id: c for item in self.items for c in item.checks}


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def wording(text: str) -> str:
    """A check's text with line breaks and spacing evened out: re-wrapping is not a change."""
    return " ".join(text.split())


# --------------------------------------------------------------------------- items


def parse_item(text: str, path: str) -> tuple[Item | None, list[str]]:
    errors: list[str] = []
    lines = COMMENT.sub("", text).splitlines()
    first = next((i for i, ln in enumerate(lines) if ln.strip()), None)
    m = TITLE.match(lines[first]) if first is not None else None
    if not m:
        return None, [f"{path}: the first line must be '# VER-NNN: Title'"]
    item_id, title = m[1], m[2].strip()
    if Path(path).parent.name != item_id:
        errors.append(f"{path}: the title says {item_id}, so its folder must be named {item_id}")

    sections: dict[str, list[str]] = {"": []}
    current = ""
    for ln in lines[first + 1:]:
        if ln.startswith("## "):
            current = ln[3:].strip()
            if current in sections:
                errors.append(f"{path}: '## {current}' appears twice")
            sections[current] = []
        else:
            sections[current].append(ln)

    fields: dict[str, str] = {}
    for ln in sections[""]:
        fm = FIELD.match(ln)
        if fm:
            fields[fm[1].strip()] = fm[2].strip()
        elif ln.strip():
            errors.append(f"{path}: unexpected line before the first section: {ln.strip()!r}")

    def ids(name: str, pattern: re.Pattern[str], allow_none: bool) -> list[str]:
        value = fields.get(name, "")
        if not value:
            errors.append(f"{path}: '- **{name}:**' is missing or empty")
            return []
        if allow_none and value.lower() == NO_HAZARD:
            return []
        out = [v for v in re.split(r"[\s,;]+", value) if v]
        bad = [v for v in out if not pattern.match(v)]
        if bad:
            errors.append(f"{path}: {name} has IDs in an unexpected form: {', '.join(bad)}")
        return out

    requirements = ids("Requirements", REQUIREMENT, allow_none=False)
    hazards = ids("Hazards", HAZARD, allow_none=True)

    criterion = "\n".join(sections.get("Acceptance criterion", [])).strip()
    if "Acceptance criterion" not in sections:
        errors.append(f"{path}: '## Acceptance criterion' is missing")
    elif not criterion:
        errors.append(f"{path}: '## Acceptance criterion' is empty")

    checks: list[Check] = []
    if "Checks" not in sections:
        errors.append(f"{path}: '## Checks' is missing")
    else:
        heading: str | None = None
        body: list[str] = []
        evidence = False  # in the part `lock` writes under a check

        def close() -> None:
            if heading is None:
                return
            text = "\n".join(body).strip()
            if not text:
                errors.append(f"{path}: {heading} has no text")
            checks.append(Check(heading, text))

        for ln in sections["Checks"]:
            hm = CHECK_HEADING.match(ln)
            if hm:
                close()
                heading, body, evidence = hm[1], [], False
                if not CHECK_ID.match(heading) or not heading.startswith(item_id + "."):
                    errors.append(f"{path}: check heading {heading!r} must be '### {item_id}.N'")
            elif heading is None:
                if ln.strip():
                    errors.append(f"{path}: text under '## Checks' before the first check heading")
            elif ln.rstrip() == EVIDENCE_LABEL or evidence:
                evidence = True
            else:
                body.append(ln)
        close()
        if not checks:
            errors.append(f"{path}: '## Checks' has no checks ('### {item_id}.1', ...)")
        seen: set[str] = set()
        for c in checks:
            if c.id in seen:
                errors.append(f"{path}: {c.id} appears twice")
            seen.add(c.id)

    item = Item(item_id, title, path, requirements, hazards, criterion, checks)
    return item, errors


def load_items(directory: Path, found: Found) -> None:
    def rel(p: Path) -> str:
        return str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p)

    for f in sorted(directory.glob("VER-*.md")):
        found.errors.append(f"{rel(f)}: each item has its own folder; move this file to "
                            f"{rel(directory / f.stem / ITEM_FILE)}")
    for folder in sorted(p for p in directory.glob("VER-*") if p.is_dir()):
        f = folder / ITEM_FILE
        if not f.is_file():
            found.errors.append(f"{rel(folder)}: the item itself goes in {rel(f)}")
            continue
        item, errors = parse_item(f.read_text(encoding="utf-8"), rel(f))
        found.errors += errors
        if item:
            found.items.append(item)
    ids = [i.id for i in found.items]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        found.errors.append(f"{dup} is defined in more than one file")


# ------------------------------------------------------------------------- evidence


def tracked_files() -> list[str]:
    """Files in git, plus new ones not yet added (but not ignored ones). Separated by NUL
    (-z), so that git writes each name as it is: otherwise it quotes names with other than
    ASCII characters, "tests/\\303\\251/test_a.py" for tests/é/test_a.py."""
    p = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                       cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                       errors="surrogateescape", check=False)
    if p.returncode == 0:
        return [f for f in p.stdout.split("\0") if f]
    return [str(f.relative_to(ROOT)) for f in ROOT.rglob("*") if f.is_file()]


def is_python_test(path: str) -> bool:
    name = Path(path).name
    return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))


def verifies_call(node: ast.expr) -> ast.Call | None:
    """`pytest.mark.verifies(...)` or `mark.verifies(...)`."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
            and node.func.attr == "verifies":
        owner = node.func.value
        if (isinstance(owner, ast.Attribute) and owner.attr == "mark") or \
                (isinstance(owner, ast.Name) and owner.id == "mark"):
            return node
    return None


def scan_python(path: str, text: str) -> tuple[list[Evidence], list[str]]:
    if "verifies" not in text:
        return [], []
    try:
        tree = ast.parse(text, filename=path)
    except SyntaxError as e:
        return [], [f"{path}: cannot be parsed ({e.msg}, line {e.lineno})"]
    lines = text.splitlines()
    tests: list[Evidence] = []
    errors: list[str] = []

    def start(node: ast.AST) -> int:
        return min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])

    def source(node: ast.AST) -> str:
        return textwrap.dedent("\n".join(ln.rstrip() for ln in lines[start(node) - 1:node.end_lineno]))

    def visit(body: list[ast.stmt], prefix: str) -> None:
        for node in body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
            ) and "verifies" in ast.unparse(node.value):
                errors.append(f"{path}:{node.lineno}: put @pytest.mark.verifies on each test "
                              "function, not in pytestmark")
            if isinstance(node, ast.ClassDef):
                if any(verifies_call(d) for d in node.decorator_list):
                    errors.append(f"{path}:{node.lineno}: put @pytest.mark.verifies on each test "
                                  f"method, not on the class {node.name}")
                visit(node.body, f"{prefix}{node.name}::")
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                calls = [c for d in node.decorator_list if (c := verifies_call(d))]
                if not calls:
                    continue
                checks: list[str] = []
                for call in calls:
                    for arg in call.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str) \
                                and CHECK_ID.match(arg.value):
                            checks.append(arg.value)
                        elif isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            errors.append(f"{path}:{call.lineno}: {arg.value!r} is not a check "
                                          "ID like \"VER-042.1\"")
                        else:
                            errors.append(f"{path}:{call.lineno}: verifies() takes check IDs "
                                          f"written out as strings, like \"VER-042.1\"")
                    if call.keywords or not call.args:
                        errors.append(f"{path}:{call.lineno}: verifies() takes one or more "
                                      "check IDs, like verifies(\"VER-042.1\")")
                if not node.name.startswith("test"):
                    errors.append(f"{path}:{node.lineno}: {node.name} carries a check ID but "
                                  "pytest does not collect it as a test")
                name = f"{prefix}{node.name}"
                tests.append(Evidence(f"{path}::{name}", path, name, sorted(set(checks)),
                                      fingerprint(source(node)), "python", start(node)))

    visit(tree.body, "")
    return tests, errors


def scan_js(path: str, text: str) -> tuple[list[Evidence], list[str]]:
    if not JS_TAG_LIKE.search(text):
        return [], []
    lines = text.splitlines()
    tests: list[Evidence] = []
    errors: list[str] = [
        f"{path}:{n + 1}: {m[0]} is not a check ID like [VER-042.4]"
        for n, ln in enumerate(lines) for m in JS_TAG_LIKE.finditer(ln) if not JS_TAG.fullmatch(m[0])
    ]
    for n, ln in enumerate(lines):
        title = next((m[2] for m in JS_STRING.finditer(ln) if JS_TAG.search(m[2])), None)
        if title is None:
            continue
        # The call starts on this line, or on the line before when the title is wrapped.
        start = n if JS_CALL.match(ln) else n - 1
        call = JS_CALL.match(lines[start]) if start >= 0 else None
        if not call:
            errors.append(f"{path}:{n + 1}: a check ID in a string that is not a test title")
            continue
        indent, fn = call[1], call[2]
        if fn == "describe":
            errors.append(f"{path}:{n + 1}: put the check ID on each test (it/test), not on "
                          "the describe block")
            continue
        end = next((k for k in range(start + 1, len(lines))
                    if lines[k].startswith(indent) and not lines[k][len(indent):].startswith((" ", "\t"))
                    and lines[k].strip().startswith(("})", ")"))), None)
        if end is None:
            errors.append(f"{path}:{n + 1}: cannot find where this test ends; keep the file "
                          "formatted with Prettier")
            continue
        checks = sorted({c.strip() for m in JS_TAG.finditer(title) for c in m[1].split(",")})
        body = "\n".join(lines[start:end + 1])
        tests.append(Evidence(f"{path}::{title}", path, title, checks, fingerprint(body), "jest",
                              start + 1))
    return tests, errors


def scanner(path: str):
    if is_python_test(path):
        return scan_python
    if JS_TEST_FILE.search(path) and "node_modules/" not in path:
        return scan_js
    return None


def load_tests(found: Found, files: list[str] | None = None) -> None:
    for path in files if files is not None else tracked_files():
        scan = scanner(path)
        full = ROOT / path
        if scan is None or not full.is_file():
            continue
        text = full.read_text(encoding="utf-8", errors="replace")
        tests, errors = scan(path, text)
        found.tests += tests
        found.errors += errors
        if tests:
            found.files[path] = fingerprint(text)
            for conftest in conftests(path):
                found.files[conftest] = fingerprint((ROOT / conftest).read_text(encoding="utf-8"))


def conftests(path: str) -> list[str]:
    """The pytest conftest.py files whose fixtures a Python test file can use."""
    if not is_python_test(path):
        return []
    parents = Path(path).parents
    return [str(d / "conftest.py") for d in parents if (ROOT / d / "conftest.py").is_file()]


def git(directory: Path, *args: str, errors: str = "replace") -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(directory), *args], capture_output=True,
                          text=True, encoding="utf-8", errors=errors, check=False)


def pinned_tag(name: str) -> str | None:
    """The git tag of the version of another repository that this one ships."""
    other = OTHER_REPOS[name]
    f = ROOT / other.pin_file
    m = re.search(other.pin, f.read_text(encoding="utf-8")) if f.is_file() else None
    return f"v{m[1]}" if m else None


def load_other_repos(found: Found, specs: list[str]) -> None:
    """Add the evidence tests of the other repositories, read from a clone of each at
    the tag of the version this repository ships. specs: NAME=DIR, for clones that are
    not next to this repository. A repository not found is not checked (found.missing)."""
    given: dict[str, Path] = {}
    for spec in specs:
        name, _, directory = spec.partition("=")
        if name not in OTHER_REPOS or not directory:
            found.errors.append(f"--repo {spec}: expected NAME=DIR, with NAME one of "
                                f"{', '.join(OTHER_REPOS)}")
        elif not (Path(directory) / ".git").exists():
            found.errors.append(f"--repo {spec}: not a git clone")
        else:
            given[name] = Path(directory)
    for name, other in OTHER_REPOS.items():
        directory = given.get(name, ROOT.parent / name)
        if name not in given and not (directory / ".git").exists():
            found.missing.add(name)
            found.warnings.append(f"{name}'s evidence tests are not checked: clone {name} to "
                                  f"{directory}, or pass --repo {name}=DIR")
            continue
        tag = pinned_tag(name)
        if tag is None:
            found.errors.append(f"{other.pin_file} does not say which version of {name} this "
                                "repository ships")
            continue
        commit = git(directory, "rev-parse", "--verify", "--quiet", f"{tag}^{{commit}}")
        if commit.returncode:
            found.errors.append(f"{directory} has no tag {tag}, the version of {name} this "
                                f"repository ships. Run: git -C {directory} fetch --tags")
            continue
        found.repos[name] = {"github": other.slug, "version": tag,
                             "commit": commit.stdout.strip()}
        # -z: file names as they are, not quoted (see tracked_files).
        grep = git(directory, "grep", "-l", "-z", "-I", "-F", "-e", "VER-", tag, "--",
                   errors="surrogateescape")
        for path in sorted(f[len(tag) + 1:] for f in grep.stdout.split("\0") if f):
            if (scan := scanner(path)) is None:
                continue
            text = git(directory, "show", f"{tag}:{path}").stdout
            tests, errors = scan(path, text)
            found.errors += [f"{name} {tag}: {e}" for e in errors]
            for t in tests:
                t.id, t.repo, t.ref = f"{name}:{t.id}", name, tag
            found.tests += tests
            if tests:
                found.files[f"{name}:{path}"] = fingerprint(text)


def validate(found: Found) -> None:
    ids = [t.id for t in found.tests]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        found.errors.append(f"two tests are both called {dup}; give one another name")
    known = found.checks
    if not found.items:
        return  # gather() reports why
    for t in found.tests:
        for c in t.checks:
            if c not in known:
                found.errors.append(f"{t.id} names {c}, which is not a check in any "
                                    "verification item")


def gather(items_dir: str | None, repos: list[str] | None = None) -> Found:
    """Items and evidence tests. The evidence list and the Evidence sections belong to the
    repository with the items, so only there are other repositories' tests read."""
    found = Found()
    directory = Path(items_dir).resolve() if items_dir else ROOT / ITEMS
    found.items_local = directory == (ROOT / ITEMS).resolve() and directory.is_dir()
    if directory.is_dir():
        load_items(directory, found)
        if not found.items and not found.errors:
            found.errors.append(f"{items_dir or ITEMS + '/'}: no verification items in this "
                                "folder, so the check IDs of the tests cannot be validated")
    else:
        found.errors.append(
            (f"--items {items_dir}" if items_dir else f"{ITEMS}/") + ": no such folder, so the "
            "evidence cannot be checked. In another repository, `check` needs --items with "
            "the platform's verification/ folder.")
    load_tests(found)
    if found.items_local and found.items:
        load_other_repos(found, repos or [])
    validate(found)
    return found


# ----------------------------------------------------------------- evidence list


def repo_of(test_id: str) -> str:
    """'odelia-viewer:path::test' -> 'odelia-viewer'; '' for a test in this repository."""
    head = test_id.split("::", 1)[0]
    return head.split(":", 1)[0] if ":" in head else ""


ABOUT = (
    "Written by `" + LOCK + "` from the items (verification/VER-NNN/README.md, the source) "
    "and the tests: do not edit. Every verification item with its checks, each check with "
    "the tests that are evidence for it, every such test with where to find it and a "
    "fingerprint of its code (and for a parametrized Python test its cases, from test "
    "results: every one must pass), and under files a fingerprint of each file with "
    "evidence tests and of the conftest.py files it uses. Tests in " + HOME_REPO + " are "
    "those of "
    "the commit this file is in; tests in another repository are those of the version under "
    "repositories, which this repository ships. A change here needs a code owner's approval. "
    "See verification/README.md."
)
ITEM_FIELDS = ("title", "source", "requirements", "hazards", "acceptance_criterion")
SCHEMA_VERSION = 1  # of evidence.json; raise it when its structure changes


def check_order(check_id: str) -> tuple[int, ...]:
    return tuple(int(n) for n in check_id[4:].split("."))


def test_entry(t: Evidence) -> dict:
    entry: dict = {"repository": t.repo or HOME_REPO}
    if t.repo:
        entry["version"] = t.ref
    entry |= {"path": t.path, "test": t.name, "line": t.line}
    if t.repo:
        entry["url"] = test_url(t)
    entry |= {"verifies": t.checks, "fingerprint": t.fingerprint}
    if t.cases:
        entry["cases"] = t.cases
    return entry


def build_list(found: Found, listed: dict | None = None) -> dict:
    """The evidence list for the code. What a repository that was not found has on the
    list stays as it is."""
    listed = listed or {}
    repos = {HOME_REPO: {"github": HOME_SLUG}} | found.repos
    repos |= {name: info for name, info in listed.get("repositories", {}).items()
              if name in found.missing}
    tests = {t.id: test_entry(t) for t in found.tests}
    tests |= {tid: entry for tid, entry in listed.get("tests", {}).items()
              if repo_of(tid) in found.missing}
    items = {
        item.id: {
            "title": item.title,
            "source": item.path,
            "requirements": item.requirements,
            "hazards": item.hazards,
            "acceptance_criterion": wording(item.criterion),
            "checks": {
                c.id: {"text": wording(c.text),
                       "tests": sorted(tid for tid, e in tests.items() if c.id in e["verifies"])}
                for c in item.checks
            },
        }
        for item in sorted(found.items, key=lambda i: check_order(i.id))
    }
    files = found.files | {key: fp for key, fp in listed.get("files", {}).items()
                           if repo_of(key + "::") in found.missing}
    return {"schema_version": SCHEMA_VERSION, "about": ABOUT,
            "repositories": dict(sorted(repos.items())), "items": items,
            "tests": dict(sorted(tests.items())), "files": dict(sorted(files.items()))}


def checks_of(listed: dict) -> dict[str, dict]:
    return {cid: c for item in listed.get("items", {}).values()
            for cid, c in item.get("checks", {}).items()}


def read_list() -> dict | None:
    path = ROOT / EVIDENCE
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def compare(listed: dict | None, found: Found) -> list[str]:
    """Differences between the evidence list and what `lock` would write now. Any change
    to a file with evidence tests is one, so the line numbers in the list are exact."""
    errors: list[str] = []
    fix = f"If that is intended, run `{LOCK}` and commit {EVIDENCE}; a code owner approves it."
    if listed is None:
        if found.items or found.tests:
            errors.append(f"{EVIDENCE} is missing. Run `{LOCK}` and commit it.")
        return errors
    if listed.get("schema_version") != SCHEMA_VERSION:
        return [f"{EVIDENCE} is in another format. Run `{LOCK}` and commit it."]
    old = listed.get("tests", {})
    new = build_list(found, listed)
    reported: set[str] = set()  # files whose changed evidence tests are already reported
    def file_of(tid: str) -> str:
        return tid.split("::", 1)[0]

    for tid, entry in old.items():
        if tid not in new["tests"]:
            errors.append(f"The evidence test {tid} (for {', '.join(entry['verifies'])}) is gone: "
                          f"deleted, renamed or no longer marked. {fix}")
            reported.add(file_of(tid))
    for tid, entry in new["tests"].items():
        before = old.get(tid)
        if before is None:
            errors.append(f"{tid} is marked as evidence for {', '.join(entry['verifies'])} but "
                          f"is not on the evidence list. {fix}")
        elif before["verifies"] != entry["verifies"]:
            errors.append(f"{tid} now proves {', '.join(entry['verifies'])} instead of "
                          f"{', '.join(before['verifies'])}. {fix}")
        elif before["fingerprint"] != entry["fingerprint"]:
            errors.append(f"{tid} changed. Make sure it still proves "
                          f"{', '.join(entry['verifies'])}. {fix}")
        else:
            continue
        reported.add(file_of(tid))
    old_files = listed.get("files", {})
    for key in sorted(set(old_files) | set(new["files"])):
        if old_files.get(key) != new["files"].get(key) and key not in reported:
            what = "fixtures for evidence tests" if key.endswith("conftest.py") else \
                "evidence tests, and changed outside them (in shared test data, helpers or " \
                "other tests)"
            errors.append(f"{key} holds {what}. Make sure the evidence tests still prove "
                          f"their checks. {fix}")
    old_repos = listed.get("repositories", {})
    for name, info in new["repositories"].items():
        if name != HOME_REPO and old_repos.get(name) != info:
            was = old_repos.get(name, {}).get("version", "no version")
            errors.append(f"{EVIDENCE} lists the evidence of {name} {was}, but this repository "
                          f"ships {info['version']}. Make sure its tests still prove their "
                          f"checks. {fix}")
    old_checks, new_checks = checks_of(listed), checks_of(new)
    for cid, info in new_checks.items():
        before = old_checks.get(cid)
        if before is None:
            errors.append(f"{cid} is not on the evidence list. Run `{LOCK}` and commit {EVIDENCE}.")
        elif before["text"] != info["text"]:
            errors.append(f"The wording of {cid} changed. " + (
                f"Make sure the tests listed for it still prove it. {fix}" if info["tests"]
                else f"Run `{LOCK}` and commit {EVIDENCE}."))
    for cid in old_checks:
        if cid not in new_checks:
            errors.append(f"{cid} is on the evidence list, but in no item. Run `{LOCK}` and "
                          f"commit {EVIDENCE}.")
    old_items = listed.get("items", {})
    for iid, item in new["items"].items():
        changed = [k for k in ITEM_FIELDS if iid in old_items and old_items[iid].get(k) != item[k]]
        if changed:
            errors.append(f"{iid}: its {', '.join(k.replace('_', ' ') for k in changed)} changed. "
                          f"Run `{LOCK}` and commit {EVIDENCE}.")
    if not errors and listed != new:
        errors.append(f"{EVIDENCE} is not what `{LOCK}` writes: was it edited by hand? Run "
                      "`lock` and commit it.")
    return errors


# --------------------------------------------------------- the evidence under checks


def label(name: str) -> str:
    """A test's name as link text: without its check IDs, and with brackets escaped."""
    text = JS_TAG.sub("", name).strip()
    return text.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")


def test_url(t: Evidence) -> str:
    """Another repository's test on GitHub, at the version this repository ships."""
    return f"https://github.com/{OTHER_REPOS[t.repo].slug}/blob/{t.ref}/{t.path}#L{t.line}"


def test_row(t: Evidence, folder: Path) -> str:
    if t.repo:
        return f"- {t.repo} {t.ref}: [{label(t.name)}]({test_url(t)}) in `{Path(t.path).name}`"
    target = Path(os.path.relpath(ROOT / t.path, folder)).as_posix()
    return f"- [{label(t.name)}]({target}#L{t.line}) in `{Path(t.path).name}`"


def check_blocks(lines: list[str]) -> list[tuple[str, int, int]]:
    """The checks under '## Checks': (ID, the line after its heading, the line after its
    last line)."""
    start = next((i for i, ln in enumerate(lines) if ln.rstrip() == "## Checks"), None)
    if start is None:
        return []
    end = next((k for k in range(start + 1, len(lines)) if lines[k].startswith("## ")),
               len(lines))
    heads = [(i, m[1]) for i in range(start + 1, end) if (m := CHECK_HEADING.match(lines[i]))]
    return [(cid, i + 1, heads[n + 1][0] if n + 1 < len(heads) else end)
            for n, (i, cid) in enumerate(heads)]


def without_blank_end(lines: list[str]) -> list[str]:
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    return lines


def sync_items(found: Found, write: bool) -> tuple[list[str], list[str]]:
    """Compare the evidence under each check with the code, or with write, rewrite it. The
    rows of a repository that was not found stay as they are. Returns (errors, files
    written)."""
    errors: list[str] = []
    written: list[str] = []
    tests = sorted(found.tests, key=lambda t: (t.repo, t.path, t.line))
    for item in found.items:
        f = ROOT / item.path
        lines = f.read_text(encoding="utf-8").splitlines()
        stale: list[str] = []
        for cid, begin, end in reversed(check_blocks(lines)):
            block = lines[begin:end]
            at = next((k for k, ln in enumerate(block) if ln.rstrip() == EVIDENCE_LABEL),
                      len(block))
            current = without_blank_end(block[at:])
            kept = [ln for ln in current if (m := OTHER_ROW.match(ln)) and m[1] in found.missing]
            rows = [test_row(t, f.parent) for t in tests if cid in t.checks] + kept
            wanted = [EVIDENCE_LABEL, "", *(rows or ["- no evidence yet"])]
            if current == wanted:
                continue
            stale.append(cid)
            lines[begin:end] = (without_blank_end(block[:at]) + ["", *wanted]
                                + [""] * (end < len(lines)))
        if not stale:
            continue
        if write:
            f.write_text("\n".join(lines).rstrip("\n") + "\n", encoding="utf-8")
            written.append(item.path)
        else:
            errors.append(f"{item.path}: the evidence under {', '.join(sorted(stale))} is "
                          f"missing or out of date. Run `{LOCK}` and commit the change; a code "
                          "owner approves it.")
    return errors, written


def check_links(found: Found) -> list[str]:
    """Links in the items to files of this repository that do not exist."""
    errors = []
    for item in found.items:
        f = ROOT / item.path
        for target in LINK.findall(COMMENT.sub("", f.read_text(encoding="utf-8"))):
            file = target.split("#", 1)[0]
            if file and not URL_SCHEME.match(target) and not (f.parent / file).exists():
                errors.append(f"{item.path}: the link {target} points to a file that does not "
                              "exist")
    return errors


# ------------------------------------------------------------------------- results


@dataclass
class Outcome:
    status: str  # passed, failed, skipped
    detail: str = ""
    # pytest: the check IDs of the test that ran, and the file and line its code starts at.
    checks: list[str] = field(default_factory=list)
    source: tuple[str, int] = ("", 0)


class ResultsError(Exception):
    """Test results that cannot be used."""


def in_repo(path: str) -> str | None:
    """A test file's absolute path, as in test results, relative to this repository; None
    if it is not in it."""
    try:
        return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
    except (ValueError, OSError):
        return None


# orthanc/tests/conftest.py makes pytest record these with each test's result, as JSON.
JUNIT_RECORD = ("verification_path", "verification_nodeid", "verification_checks",
                "verification_source")


def junit_record(case: ET.Element) -> tuple[str, str, list[str], tuple[str, int]] | None:
    """The test that a result is from, as recorded with it: its file, node ID and check IDs,
    and the file and line its code starts at. None if that is not recorded."""
    props = {p.get("name"): p.get("value") for p in case.iter("property")}
    try:
        file, nodeid, checks, (source, line) = (json.loads(props[name]) for name in JUNIT_RECORD)
        if not all(isinstance(text, str) for text in (file, nodeid, source, *checks)):
            return None
        return file, nodeid, sorted(set(checks)), (in_repo(source) or source, line + 1)
    except (KeyError, TypeError, ValueError):
        return None


def parse_junit(text: str) -> dict[tuple[str, str, str], list[Outcome]]:
    """(test file in this repository, Class::Nested or "", name) -> outcomes; a
    parametrized test has one per case. Each result is taken to be from the file and
    test that pytest recorded with it, not guessed from its dotted classname, which can
    fit several files. Results without that record, or of files outside this repository,
    are left out."""
    out: dict[tuple[str, str, str], list[Outcome]] = {}
    cases = list(ET.fromstring(text).iter("testcase"))
    recorded = 0
    for case in cases:
        record = junit_record(case)
        if record is None:
            continue
        recorded += 1
        file, nodeid, checks, source = record
        path = in_repo(file)
        # As pytest splits a node ID: the parameters, from the first "[", are the
        # name's, whatever they contain.
        head, bracket, params = nodeid.partition("[")
        parts = head.split("::")
        if path is None or len(parts) < 2:
            continue
        if case.find("failure") is not None or case.find("error") is not None:
            o = Outcome("failed")
        elif (s := case.find("skipped")) is not None:
            o = Outcome("skipped", s.get("message", ""))
        else:
            o = Outcome("passed")
        o.checks, o.source = checks, source
        key = (path, "::".join(parts[1:-1]), parts[-1] + bracket + params)
        out.setdefault(key, []).append(o)
    if cases and not recorded:
        raise ResultsError("its tests do not record which test ran, so none of them counts as "
                           "evidence. The hook pytest_itemcollected in orthanc/tests/conftest.py "
                           "records them; tests elsewhere need the same hook")
    return out


JEST_STATUS = {"passed": "passed", "failed": "failed"}


def parse_jest(text: str) -> dict[tuple[str, str], list[Outcome]]:
    """(test file in this repository, title) -> outcomes. Jest names each file by its
    absolute path; files outside this repository are left out."""
    out: dict[tuple[str, str], list[Outcome]] = {}
    for suite in json.loads(text).get("testResults", []):
        path = in_repo(suite.get("name", ""))
        if path is None:
            continue
        for a in suite.get("assertionResults", []):
            status = JEST_STATUS.get(a.get("status", ""), "skipped")
            out.setdefault((path, a.get("title", "")), []).append(
                Outcome(status, a.get("status", ""))
            )
    return out


PLAIN = None  # the case without parameters in its name: test_a, not test_a[x]


def case_label(case: str | None) -> str:
    return "(without parameters)" if case is PLAIN else f"[{case}]"


def case_order(case: str | None) -> tuple[bool, str]:
    return case is not PLAIN, case or ""


@dataclass
class Results:
    junit: dict[tuple[str, str, str], list[Outcome]] = field(default_factory=dict)
    jest: dict[tuple[str, str], list[Outcome]] = field(default_factory=dict)

    def load(self, path: str) -> None:
        text = Path(path).read_text(encoding="utf-8")
        parsed, into = (parse_junit(text), self.junit) if text.lstrip().startswith("<") \
            else (parse_jest(text), self.jest)
        for key, outcomes in parsed.items():
            into.setdefault(key, []).extend(outcomes)

    def cases_run(self, t: Evidence) -> dict[str | None, list[Outcome]]:
        """A test's outcomes by case: by its parameters for a parametrized Python test
        ("x-1" of test_a[x-1]), else under PLAIN. Outcomes of other code that ran under the
        test's name are left out; other_code() reports them."""
        if t.kind == "jest":
            os_ = self.jest.get((t.path, t.name), [])
            return {PLAIN: os_} if os_ else {}
        classes, _, func = t.name.rpartition("::")
        found: dict[str | None, list[Outcome]] = {}
        for (path, cls, name), os_ in self.junit.items():
            if path != t.path or cls != classes or \
                    not (os_ := [o for o in os_ if is_result_of(t, o)]):
                continue
            if name == func:
                found.setdefault(PLAIN, []).extend(os_)
            elif name.startswith(func + "[") and name.endswith("]"):
                found.setdefault(name[len(func) + 1:-1], []).extend(os_)
        return found


def is_result_of(t: Evidence, o: Outcome) -> bool:
    """Whether the code that ran is the listed test's. Its file and name do not say so:
    a later function of the same name replaces a test, and pytest then runs that one."""
    return o.source == (t.path, t.line) and o.checks == t.checks


def other_code(found: Found, results: Results) -> dict[str, str]:
    """Where the tests that pytest ran differ from the tests found in the code, by test:
    other code that ran under an evidence test's name, and tests that carry check IDs but
    that scan_python() does not find, such as one inside an `if`."""
    tests = {t.id: t for t in found.tests if t.kind == "python" and not t.repo}
    errors: dict[str, str] = {}
    for (path, cls, name), outcomes in results.junit.items():
        tid = "::".join(part for part in (path, cls, name.partition("[")[0]) if part)
        t = tests.get(tid)
        for o in outcomes:
            where, ids = f"{o.source[0]}:{o.source[1]}", ", ".join(o.checks)
            if t is None and o.checks:
                errors[tid] = (
                    f"pytest ran {tid} ({where}), which carries {ids}, but it is not found in the "
                    "code as an evidence test. Write it out in its test file, at the top level or "
                    "in a class (not inside an `if` or a loop, inherited or imported), and put the "
                    "check IDs on the test function, not on one of its cases.")
            elif t is not None and not is_result_of(t, o):
                errors[tid] = (
                    f"The evidence test {tid} is at {t.path}:{t.line} and carries "
                    f"{', '.join(t.checks)}, but what ran under its name is at {where} and "
                    f"carries {ids or 'no check ID'}, so that result does not count. If the file "
                    "changed after the tests ran, run them again. Otherwise give each test a name "
                    "of its own, put the check IDs on the test function, not on one of its cases, "
                    "and use functools.wraps in decorators of your own.")
    return errors


VERDICTS = ("failed", "skipped", "not run", "passed")  # worst first


def worst(verdicts: list[str]) -> str:
    return min(verdicts, key=VERDICTS.index)


def verdict(outcomes: list[Outcome]) -> str:
    if not outcomes:
        return "not run"
    for status in ("failed", "skipped"):
        if any(o.status == status for o in outcomes):
            return status
    return "passed"


def test_verdict(t: Evidence, results: Results) -> tuple[str, str]:
    """A test's verdict, the worst of its cases, and which of its cases have that verdict
    ("" if all, or if it has one). The cases are those recorded on the evidence list:
    one that did not run counts as "not run", even if all the others passed."""
    runs = results.cases_run(t)
    if t.cases is None:
        return verdict([o for os_ in runs.values() for o in os_]), ""
    expected: list[str | None] = [*t.cases] or [PLAIN]
    by_case = {c: verdict(runs.get(c, [])) for c in expected}
    v = worst(list(by_case.values()))
    bad = [c for c in expected if by_case[c] == v]
    if len(bad) == len(expected):
        return v, ""
    shown = ", ".join(case_label(c) for c in bad[:5]) + (", …" if len(bad) > 5 else "")
    return v, f"{len(bad)} of {len(expected)} cases: {shown}"


def check_results(found: Found, results: Results) -> list[str]:
    """This repository's evidence tests that did not pass, each of their recorded cases.
    Other repositories' tests run in their own CI."""
    other = other_code(found, results)
    errors = list(other.values())
    for t in found.tests:
        if t.repo:
            continue
        checks = ", ".join(t.checks)
        if t.cases is not None:
            runs, listed = set(results.cases_run(t)), set(t.cases or [PLAIN])
            if extra := sorted(runs - listed, key=case_order):
                names = ", ".join(case_label(c) for c in extra)
                errors.append(f"The evidence test {t.id} ran cases that are not on the evidence "
                              f"list: {names}. If that is intended, run the tests and then "
                              f"`{LOCK} --results <their JUnit XML>`, and commit {EVIDENCE}; a "
                              "code owner approves it.")
                if not runs & listed:
                    continue  # none of the cases listed ran, only others: that says it
        v, which = test_verdict(t, results)
        which = f" ({which})" if which else ""
        if v == "not run" and t.id not in other:  # else it is reported: other code ran
            errors.append(f"The evidence test {t.id} (for {checks}) did not run{which}. Evidence "
                          "tests must run on every pull request, all their cases.")
        elif v == "failed":
            errors.append(f"The evidence test {t.id} (for {checks}) failed{which}.")
        elif v == "skipped":
            errors.append(f"The evidence test {t.id} (for {checks}) was skipped{which}. Evidence "
                          "tests must run, not skip.")
    return errors


# -------------------------------------------------------------------------- report


def repo_version() -> str:
    for name in VERSION_FILES:
        if (ROOT / name).exists():
            return (ROOT / name).read_text(encoding="utf-8").strip()
    return "?"


def git_commit() -> str:
    p = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                       capture_output=True, text=True, check=False)
    return p.stdout.strip() if p.returncode == 0 else "?"


def repo_name() -> str:
    if os.environ.get("GITHUB_REPOSITORY"):
        return os.environ["GITHUB_REPOSITORY"].split("/")[-1]
    return ROOT.name


def cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def linked(tid: str, url: str | None) -> str:
    text = f"`{tid}`".replace("|", "\\|")
    return f"[{text}]({url})" if url else text


def report(found: Found, results: Results | None, errors: list[str] | None = None) -> str:
    """Markdown: a plan without results, a report with them, and the problems found, if
    any. Tests link to their code: in GitHub Actions, at the commit that was tested; in
    another repository, at the version this one ships."""
    kind = "report" if results else "plan"
    errors = errors or []
    slug, sha = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GITHUB_SHA")
    tests_for: dict[str, list[Evidence]] = {}
    for t in found.tests:
        for c in t.checks:
            tests_for.setdefault(c, []).append(t)

    def status(c: Check) -> str:
        """passed, failed, skipped, not run (the worst of its tests here) or planned;
        else "in <repository> <version>"; else "no evidence yet"."""
        tests = tests_for.get(c.id, [])
        here = [t for t in tests if not t.repo]
        there = sorted({f"{t.repo} {t.ref}" for t in tests if t.repo})
        if here:
            local = "planned" if results is None else \
                worst([test_verdict(t, results)[0] for t in here])
            return local + "".join(f", and in {r}" for r in there)
        if there:
            return "in " + ", ".join(there)
        return "no evidence yet"

    def evidence(t: Evidence) -> str:
        if t.repo:
            return f"{t.repo} {t.ref}: {linked(f'{t.path}::{t.name}', test_url(t))}"
        link = linked(t.id, f"https://github.com/{slug}/blob/{sha}/{t.path}#L{t.line}"
                      if slug and sha else None)
        if results is None:
            return link
        v, which = test_verdict(t, results)
        return f"{link} ({v}{': ' + which if which else ''})"

    lines = [
        f"# Verification {kind}: {repo_name()} {repo_version()}",
        "",
        f"Commit `{git_commit()}`, generated {dt.datetime.now(dt.UTC):%Y-%m-%d %H:%M} UTC "
        f"from `verification/` and {'the test results of this run' if results else 'the code'}.",
        "",
    ]

    def done(lines: list[str]) -> str:
        if errors:
            lines += ["", "**To fix:**", "", *(f"- {cell(e)}" for e in errors)]
        return "\n".join(lines) + "\n"

    if errors:
        n = len(errors)
        lines += [f"**The check failed:** {n} problem{'s' * (n != 1)}, listed under **To fix** "
                  f"at the end. Until {'they are' if n != 1 else 'it is'} fixed, this {kind} is "
                  "not valid evidence.", ""]
    if not found.items:
        return done(lines + ["No verification items found."])
    local = [t for t in found.tests if not t.repo]
    if results is not None:
        bad = sum(test_verdict(t, results)[0] != "passed" for t in local)
        lines.append(f"**Result:** all {len(local)} evidence tests of this repository passed."
                     if not bad else
                     f"**Result:** {bad} of {len(local)} evidence tests of this repository did "
                     "not pass: they failed, were skipped or did not run.")
    states_all = [status(c) for item in found.items for c in item.checks]
    if unproven := sum(s == "no evidence yet" for s in states_all):
        lines.append(f"{unproven} of {len(states_all)} checks have no evidence yet.")
    if others := sorted({f"{t.repo} {t.ref}" for t in found.tests if t.repo}):
        lines.append(f"Tests in {', '.join(others)} (the version this one ships) run in that "
                     "repository's own CI.")
    lines += ["", "| Item | Title | Requirements | Hazards | Checks |",
              "| --- | --- | --- | --- | --- |"]
    for item in found.items:
        states = [status(c) for c in item.checks]
        here = sum(s.split(",")[0] == ("passed" if results else "planned") for s in states)
        summary = f"{here} of {len(item.checks)} {'passed' if results else 'with tests here'}"
        for repo in sorted({s[3:] for s in states if s.startswith("in ")}):
            summary += f", {sum(s == 'in ' + repo for s in states)} with tests in {repo}"
        if missing := sum(s == "no evidence yet" for s in states):
            summary += f", {missing} without evidence yet"
        lines.append(f"| [{item.id}](#{item.id.lower()}) | {cell(item.title)} | "
                     f"{', '.join(item.requirements)} | {', '.join(item.hazards) or 'none'} | "
                     f"{summary} |")
    for item in found.items:
        lines += [
            "",
            f"## {item.id}",
            "",
            f"**{item.title}** · Requirements: {', '.join(item.requirements)} · "
            f"Hazards: {', '.join(item.hazards) or 'none'} · Source: `{item.path}`",
            "",
            f"Acceptance criterion: {cell(item.criterion)}",
            "",
            "| Check | Statement | Evidence | Result |",
            "| --- | --- | --- | --- |",
        ]
        for c in item.checks:
            tests = sorted(tests_for.get(c.id, []), key=lambda t: (t.repo, t.path, t.line))
            cells = "<br>".join(evidence(t) for t in tests) or "—"
            lines.append(f"| {c.id} | {cell(c.text)} | {cells} | {status(c)} |")
    return done(lines)


# ------------------------------------------------------------------------ commands


def report_problems(errors: list[str], warnings: list[str]) -> None:
    annotate = os.environ.get("GITHUB_ACTIONS") == "true"
    for level, messages in (("error", errors), ("warning", warnings)):
        for msg in messages:
            print(f"::{level}::{msg}" if annotate else f"{level}: {msg}")


def write_summary(text: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


def load_results(paths: list[str] | None) -> tuple[Results | None, list[str]]:
    """The test results, and the files that could not be read."""
    if not paths:
        return None, []
    results, errors = Results(), []
    for p in paths:
        try:
            if not Path(p).is_file():
                errors.append(f"No test results at {p}: the tests did not run, so their "
                              "evidence cannot be checked.")
                continue
            results.load(p)
        except ResultsError as e:
            errors.append(f"{p}: {e}.")
        except OSError as e:
            errors.append(f"{p}: cannot be read ({e}).")
        except (ET.ParseError, ValueError, AttributeError, TypeError) as e:
            errors.append(f"{p}: not JUnit XML or Jest JSON test results ({e}).")
    return results, errors


def recorded_cases(found: Found, listed: dict | None) -> None:
    """For `check`: the cases of this repository's Python tests, as the list records them.
    A test the list does not have, or has in another form, is reported by compare()."""
    for t in found.tests:
        entry = (listed or {}).get("tests", {}).get(t.id)
        if t.kind == "python" and not t.repo and entry is not None:
            t.cases = entry.get("cases", [])


def record_cases(found: Found, listed: dict | None, results: Results | None) -> list[str]:
    """For `lock`: which cases each Python evidence test here runs. From the results
    given, else as listed if neither the test nor its file nor its conftest.py files
    changed. Returns the tests for which neither is possible."""
    errors = []
    old_tests = (listed or {}).get("tests", {})
    old_files = (listed or {}).get("files", {})
    for t in found.tests:
        if t.kind != "python" or t.repo:
            continue
        if results is not None and (runs := results.cases_run(t)):
            # A test with cases records all of them, also one whose ID pytest hides.
            t.cases = sorted(runs, key=case_order) if set(runs) != {PLAIN} else []
            before = old_tests.get(t.id, {}).get("cases", [])
            if t.id in old_tests and before != t.cases:
                def count(cases: list[str | None]) -> str:
                    return f"{len(cases)} case{'s' * (len(cases) != 1)}" if cases else "no cases"
                print(f"{t.id}: {count(t.cases)} now, {count(before)} before. Check that every "
                      "case it should run did.")
            continue
        entry = old_tests.get(t.id)
        uses = {t.path} | {str(d / "conftest.py") for d in Path(t.path).parents}
        if entry is not None and entry["fingerprint"] == t.fingerprint and \
                all(old_files.get(f) == found.files.get(f) for f in uses):
            t.cases = entry.get("cases", [])
        elif results is not None:
            errors.append(f"{t.id} is not in the test results given: run it, and pass its "
                          "results, so that the list records which cases it runs.")
        else:
            errors.append(f"{t.id} is new or changed, or its file or fixtures are: run the "
                          f"tests, then `{LOCK} --results <their JUnit XML>` (e.g. "
                          "orthanc/outputs/pytest.xml), so that the list records which cases "
                          "it runs.")
    return errors


def cmd_check(args: argparse.Namespace) -> int:
    found = gather(args.items, args.repo)
    errors, warnings = list(found.errors), list(found.warnings)
    if found.items_local:
        listed = read_list()
        recorded_cases(found, listed)
        errors += compare(listed, found) + sync_items(found, write=False)[0] \
            + check_links(found)
    results, unreadable = load_results(args.results)
    errors += unreadable
    if results is not None and not unreadable:
        errors += check_results(found, results)
    report_problems(errors, warnings)
    summary = report(found, results, errors)
    write_summary(summary)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(summary, encoding="utf-8")
    n = len(found.tests)
    print(f"{len(found.items)} verification items, {n} evidence test{'s' * (n != 1)}: "
          + ("problems found" if errors else "OK"))
    return 1 if errors else 0


def cmd_lock(args: argparse.Namespace) -> int:
    found = gather(None, args.repo)
    errors = list(found.errors)
    if not found.items:
        errors.append(f"There are no verification items in {ITEMS}/. The evidence list is kept "
                      "with them, in odelia-viewer-platform: run lock there.")
    results, unreadable = load_results(args.results)
    errors += unreadable
    if not errors and results is not None:
        errors += other_code(found, results).values()
    if not errors:
        errors += record_cases(found, read_list(), results)
    report_problems(errors, found.warnings)
    if errors:
        print("Fix the problems above first; nothing was changed.")
        return 1
    path = ROOT / EVIDENCE
    path.write_text(json.dumps(build_list(found, read_list()), indent=2, ensure_ascii=False)
                    + "\n", encoding="utf-8")
    print(f"Wrote {EVIDENCE}: {len(found.tests)} evidence tests.")
    for f in sync_items(found, write=True)[1]:
        print(f"Wrote the evidence under the checks of {f}.")
    print("Commit the changes with your change.")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    items_help = ("the folder with the VER-NNN item folders "
                  "(default: verification/ in this repository)")
    repo_help = ("a git clone of another repository whose tests are evidence here, like "
                 "odelia-viewer=../odelia-viewer (the default); it is read at the tag of the "
                 "version this repository ships; repeatable")
    results_help = "JUnit XML or Jest JSON results; repeatable"
    c = sub.add_parser("check", help="check the items, the evidence list and test results")
    c.add_argument("--results", action="append", help=results_help)
    c.add_argument("--items", help=items_help)
    c.add_argument("--repo", action="append", metavar="NAME=DIR", help=repo_help)
    c.add_argument("--output", help="also write the verification report (the plan, without "
                   "results), with any problems found, to this Markdown file")
    c.add_argument("--root", help="the repository whose tests are checked (default: the one "
                   "this script is in). odelia-viewer's CI runs the platform's script with "
                   "--root pointing to the viewer")
    c.set_defaults(func=cmd_check)
    c = sub.add_parser("lock", help="rewrite verification/evidence.json and the evidence "
                                    "under each check from the code")
    c.add_argument("--results", action="append", help="JUnit XML of a pytest run, for the "
                   "cases of new or changed Python evidence tests; repeatable")
    c.add_argument("--repo", action="append", metavar="NAME=DIR", help=repo_help)
    c.set_defaults(func=cmd_lock)
    args = p.parse_args(argv)
    if args.command == "check" and args.root:
        global ROOT
        ROOT = Path(args.root).resolve()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

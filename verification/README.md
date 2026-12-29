# Verification

This folder says what ODELIA must be proven to do, and which tests prove it. It
replaces the "ODELIA Verification evidence" database in Confluence, one item at a time.

```
verification/
  README.md        this overview
  TEMPLATE.md      the starting point for a new item
  evidence.json    the tests that prove the checks, here and in odelia-viewer
  VER-042/
    README.md      the item
```

- **`VER-NNN/`**: one folder per verification item. Its `README.md` is the item's
  source: the only place it is written. It links the item to requirements (SRS) and
  hazards (hazard register), states the acceptance criterion, and splits it into
  **checks** (`VER-042.1`, `VER-042.2`, ...): short statements that a test can prove.
  Under each check, **Evidence** lists the tests that prove it, with links to their
  code; a script writes that part. Anything else the item needs, like manual test
  steps, goes in the same folder.
- **`evidence.json`**: a copy for machines, which a script writes from the items and
  the tests; nobody edits it. It has every item (title, requirements, hazards,
  acceptance criterion) and its checks, each check with the tests that prove it (an
  empty list if none do yet), and every such test with its repository, file, line and,
  for odelia-viewer, the version and a link. A fingerprint of each file that has
  evidence tests and of the `conftest.py` files whose fixtures it can use lets GitHub
  notice any change to the evidence. A test that runs in several cases (pytest's
  `parametrize`) has its cases listed too: each of them must pass.

Changes to this folder need a code owner's approval (`.github/CODEOWNERS`).

### Tests in odelia-viewer

Some checks are about the viewer, so their tests are in odelia-viewer. They count at the
viewer version this repository ships, the one `docker-compose.yml` pins, and they are on
the same list, which also names that version and its exact commit. The evidence links
point to that version. A new viewer test counts once a viewer release that has it is
pinned here.

To read them, the script needs a clone of odelia-viewer next to this repository, as
`../odelia-viewer`. It reads that version's tag in the clone, whatever branch is checked
out. GitHub fetches that version itself. Without the clone, the viewer tests are not
checked on your computer, and `lock` keeps them as listed.

odelia-viewer's own CI runs its tests on every pull request and, with this repository's
script, checks that their check IDs exist here and that its evidence tests passed. A
viewer pull request cannot be merged, and a viewer version cannot be released, unless
they pass. The viewer has no list and no copy of the script of its own.

## How to verify an item yourself

Take [VER-042](VER-042/README.md) as an example.

1. **Read the checks.** Each one is a single statement. Together they should add up to
   the acceptance criterion; "How the checks prove it" explains how.
2. **Read the tests.** Under each check, Evidence links to the tests that prove it.
   A test is evidence because it carries the check's ID, like
   `@pytest.mark.verifies("VER-042.1")` above the test. Ask: if the statement were false,
   would this test fail?
3. **Read the code** the tests exercise: from the test, follow the functions it calls.
4. **See that the tests passed.** The verification report lists every check with its
   tests and their results. Each pull request shows it in the summary of the
   **Python tests** job, and each release has it attached (`verification-report.md`).

## What GitHub checks on every pull request

The **Python tests** job runs `.github/scripts/verification.py check`. A pull request
cannot be merged until the job passes. It fails when:

- an evidence test failed, was skipped, or did not run, or one of its cases did, or it
  ran a case that is not on the list. However a case was left out (a `-k` option,
  pytest settings, a hook), it counts as not run;
- other code ran under an evidence test's name, like a later function of the same name in
  its file, or a test that carries a check ID ran but is not found in the code (see "For
  developers");
- an evidence test was deleted, renamed or changed, or a new one was added, and
  `evidence.json` was not updated to match. Any change to a file that has evidence tests
  counts, including its helpers and fixtures and the `conftest.py` files it uses, and so
  does a new viewer version being pinned;
- an item or a check was added, removed or changed, and `evidence.json` was not
  updated to match;
- the evidence under a check does not match the tests;
- an item is not in the format below, a test names a check that does not exist, or a
  link in an item points to a file of this repository that does not exist;
- this folder is missing or has no items.

Updating `evidence.json` and the evidence under the checks is a change to this folder,
so a code owner sees and approves every change to the evidence. The job summary shows
the verification report: every check, its tests and their results.

## For developers

**Make a test evidence for a check.** Mark it with the check's ID:

```python
@pytest.mark.verifies("VER-042.1")
def test_feedback_is_stored_with_the_identity_of_its_result(...):
```

In odelia-viewer (Jest), put the ID in square brackets at the end of the title:

```ts
it('sends the identity of the result on screen [VER-042.4]', async () => {
```

Mark each test separately, not a class or `describe` block. In Python, write the test out
at the top level of its file or in a class there, with a name of its own: not inside an
`if` or a loop, inherited or imported. A decorator of your own on it must use
`functools.wraps`, or pytest sees the decorator's function instead of the test and its
result does not count. Every pull request runs the unit tests and all evidence tests
with `-m 'unit or verifies'`. Integration tests in `tests/verification/` start their
own disposable services. [VER-001](VER-001/README.md) needs Docker or Podman
to build and run the viewer's Orthanc locally. Tests in `tests/integration/` that
depend on an existing deployment stay outside this run.

pytest records with each result which test ran: its file and node ID, its check IDs and
the line its code starts at (a hook in `orthanc/tests/conftest.py`). Jest records each
test file's full path. `check` and `lock` match the results to the evidence tests by these
alone, so a result counts only for the test that produced it, never for another test of
the same name. After you edit a file with evidence tests, run them again before `lock`.

Keep evidence tests in files of their own, like
`orthanc/tests/unit/viewer/test_feedback_association.py`, with the helpers they need.
Any change to such a file needs `lock`, and so a code owner's approval; other tests are
better kept elsewhere.

**Then update the list** and commit it with your change:

```sh
cd orthanc && pytest tests -m 'unit or verifies' --junitxml=outputs/pytest.xml && cd ..
python3 .github/scripts/verification.py lock --results orthanc/outputs/pytest.xml
```

This rewrites `evidence.json` and the evidence under each check. Do the same after you
change or delete an evidence test, or add, remove or reword a check. `check` tells you
when it is needed. The test results tell `lock` which cases each test runs. They are
needed when a Python evidence test, its file or its `conftest.py` files changed;
otherwise `lock` keeps the cases as listed and `--results` can be left out. Before you
run `lock`, make sure each listed test still proves its check and ran all its cases
(`lock` says when their number changes): that is what the code owner approves.

In odelia-viewer, nothing needs updating: run `lock` here when a new viewer version is
pinned and `check` asks for it. If the clone next to this repository does not have that
version yet, `git -C ../odelia-viewer fetch --tags` gets it.

**Add an item** by creating its folder, `verification/VER-NNN/`, and copying
`TEMPLATE.md` into it as `README.md`; the template's comments say what goes where.
Keep the format: the title line `# VER-NNN: Title`, the `Requirements` and `Hazards`
lines (`none` if there is no hazard), `## Acceptance criterion`, and `## Checks` with
one `### VER-NNN.N` heading per check. Other sections, like "How the checks prove it",
are free text, and `<!-- comments -->` are ignored. Then run `lock` to add the evidence
under each check. An item can be merged before its tests exist; its checks then show
"no evidence yet".

**See the report** for your branch:

```sh
cd orthanc && pytest tests -m 'unit or verifies' --junitxml=outputs/pytest.xml && cd ..
python3 .github/scripts/verification.py check --results orthanc/outputs/pytest.xml --output report.md
```

`report.md` then holds the report, with any problems `check` found. Without `--results`
it holds the plan: the checks and the tests that will prove them.

## Not covered yet

- Evidence that is not an automated test (manual tests, reviews, usability and clinical
  documents) has no format yet; such checks show "no evidence yet".
- The fingerprint covers the files that have evidence tests and their `conftest.py`
  files, not code they import from elsewhere, such as shared test utilities. Reviewers
  check changes to those as usual.
- A pytest hook can replace what a test runs after pytest has recorded which test it is,
  and `check` does not notice. In a `conftest.py` that evidence tests use, such a change
  needs a code owner's approval; in a pytest plugin, only the usual review can catch it.
- A check with no evidence yet does not hold back a release. The report counts such
  checks and shows each one as "no evidence yet".
- The results of odelia-viewer's tests come from its own CI: a viewer version is
  released only when its tests pass. This repository does not run them again, and does
  not yet attach their results to its own report.
- Requirement and hazard IDs are checked for their form, not looked up in Confluence.
- The report is not yet published to Confluence; on every push to `main` it is saved
  with the test results (`verification-report.md` in the `test-py-<commit>` artifact).

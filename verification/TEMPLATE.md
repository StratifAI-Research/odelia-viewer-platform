# VER-NNN: Short name of what is verified

<!--
Template for a verification item. To start one:
  1. Create the folder verification/VER-NNN/ (the item's number, e.g. VER-013).
  2. Copy this file into it as README.md and replace NNN everywhere.
  3. Fill in the parts below. Text inside these comment markers is guidance: it does not
     appear in reports, and you may delete it.
  4. Run `python3 .github/scripts/verification.py lock`, with `--results` and the test
     results if you added or changed Python evidence tests (see verification/README.md).
     It adds "Evidence" under each check: the tests that prove it, with links to their
     code. Do not write that part yourself.
Other files the item needs (manual test steps, a table of cases) go in the same folder.
See verification/README.md for how items, checks and evidence tests fit together.
-->

- **Requirements:** FR-XX-000 <!-- SRS IDs, separated by commas -->
- **Hazards:** HAZ-000 <!-- hazard register IDs, or the word: none -->

## Acceptance criterion

<!-- The item's acceptance criterion, as in the verification database. -->
What must be true for this item to count as verified.

## How the checks prove it

<!--
Optional, free text: what the checks cover and how, in words a reviewer without the
code can follow. Name the values, cases or configurations the tests use.
-->
How the checks below add up to the acceptance criterion.

## Checks

<!--
One heading per check, numbered from 1. Each check is one statement that a test (or,
later, a manual test or review) can prove or disprove: concrete, observable, and about
one thing. Mark the tests that prove it with the check's ID (verification/README.md).
-->

### VER-NNN.1

The first statement to prove.

### VER-NNN.2

The second statement to prove.

# VER-042: Feedback-to-output association

- **Requirements:** FR-DM-008
- **Hazards:** HAZ-043

## Acceptance criterion

Recorded feedback remains associated with the correct study, AI output and processing
session.

## How the checks prove it

Feedback is stored against the AI result it was given for. Four values identify that
result: the study UID, the model name, the model version and the result time. The result
time tells one processing run (session) from the next, so a new run of the same model on
the same study is a different result. The tests use several studies, models, model
versions and runs, and read the feedback back both from storage and through the service
the viewer uses. The viewer tests switch between results that differ in one of these
values only and show different predictions, and they let the feedback service answer
late, after the reader has moved on to another result.

## Checks

<!-- The Evidence under each check is written by `python3 .github/scripts/verification.py lock`. -->

### VER-042.1

Feedback sent to the feedback service is stored with the study UID, model name, model
version and result time of its AI result, exactly as sent.

**Evidence:**

- [test_feedback_is_stored_with_the_identity_of_its_result](../../orthanc/tests/unit/viewer/test_feedback_association.py#L96) in `test_feedback_association.py`

### VER-042.2

Feedback that is missing any of these four values, or has one empty, is rejected, and
nothing is stored.

**Evidence:**

- [test_feedback_with_an_empty_identity_value_is_rejected](../../orthanc/tests/unit/viewer/test_feedback_association.py#L108) in `test_feedback_association.py`
- [test_feedback_with_a_missing_identity_value_is_rejected](../../orthanc/tests/unit/viewer/test_feedback_association.py#L116) in `test_feedback_association.py`

### VER-042.3

Feedback stored for one AI result is never returned for another: not for a different
study, model, model version or processing run.

**Evidence:**

- [test_feedback_is_returned_only_for_its_own_result](../../orthanc/tests/unit/viewer/test_feedback_association.py#L124) in `test_feedback_association.py`
- [test_the_service_returns_feedback_only_for_its_own_result](../../orthanc/tests/unit/viewer/test_feedback_association.py#L143) in `test_feedback_association.py`
- [test_results_without_feedback_return_none](../../orthanc/tests/unit/viewer/test_feedback_association.py#L157) in `test_feedback_association.py`

### VER-042.4

The viewer sends feedback with the identity of the AI result currently on screen, and
clears the form when a different result is selected. An answer from the feedback service
about the result shown before does not change the form of the result now on screen.

**Evidence:**

- no evidence yet

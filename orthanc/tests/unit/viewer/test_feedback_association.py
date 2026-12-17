"""Evidence for VER-042: feedback stays linked to the AI result it was given for.

FR-DM-008 requires feedback to stay traceable to its study, AI output and processing
session (verification/VER-042/README.md). Four values identify the AI result: study
UID, model name, model version and result time; the result time tells one processing run
from the next. These tests use several studies, models, versions and runs, and read
feedback back, from storage and through the service the viewer uses, rather than trusting
what the save call returns.
"""

import contextlib
import importlib
import json
from types import ModuleType

import pytest

IDENTITY = ("study_uid", "model_name", "model_version", "result_ts")

# Distinguishable, realistic values: a long DICOM UID, a model name with a space, a
# pre-release version and a result time with a time-zone offset and microseconds.
RESULT = {
    "study_uid": "1.2.826.0.1.3680043.8.498.10123456789012345678901234567890",
    "model_name": "MST AI model",
    "model_version": "2.1.0-rc1",
    "result_ts": "2026-03-04T05:06:07.123456+01:00",
}

# Each differs from RESULT in one value only. "another study" extends the UID, so a
# prefix match would wrongly pair them.
OTHER = {
    "another study": {**RESULT, "study_uid": RESULT["study_uid"] + ".2"},
    "another model": {**RESULT, "model_name": "MST AI model v2"},
    "another model version": {**RESULT, "model_version": "2.1.0"},
    "another processing run": {**RESULT, "result_ts": "2026-03-04T05:16:07.123456+01:00"},
}


@pytest.fixture
def fb(tmp_path, monkeypatch) -> ModuleType:
    monkeypatch.setenv("ORTHANC_FEEDBACK_DB_DIR", str(tmp_path))
    monkeypatch.setenv("ORTHANC_FEEDBACK_DB_PATH", str(tmp_path / "fb.sqlite"))
    import feedback_db

    importlib.reload(feedback_db)
    return feedback_db


@pytest.fixture
def routes(fb) -> ModuleType:
    import feedback_routes

    importlib.reload(feedback_routes)
    return feedback_routes


def feedback(result=RESULT, user="reader-1", left=1, right=-1, **extra):
    return {**result, "user_id": user, "verdict_L": left, "verdict_R": right, **extra}


def submit(routes, out_factory, payload) -> int:
    out = out_factory()
    routes.FeedbackSubmit(out, "/feedback/submit", method="POST", body=json.dumps(payload))
    return out.status


def stored(fb) -> list[dict]:
    """Every stored feedback event, read back from the database."""
    return list(fb.export_rows_ndjson(None, None, None, None, "history"))


def read(routes, out_factory, result) -> dict:
    """The feedback for an AI result, read through the service the viewer uses."""
    out = out_factory()
    routes.FeedbackRead(out, "/feedback/read", method="GET", get={**result, "includeUsers": "true"})
    assert out.status == 200, out.body
    return json.loads(out.body)


def answers(data: dict) -> list[tuple[str, int, int]]:
    return [(u["user_id"], u["verdict_L"], u["verdict_R"]) for u in data["users"]]


def registered(fb) -> int:
    """How many AI results the database knows."""
    fb.initialize()
    with contextlib.closing(fb._connect()) as cx:
        return cx.execute("SELECT COUNT(*) FROM ai_result_ref").fetchone()[0]


@pytest.fixture
def new_out(out):
    return lambda: type(out)()


@pytest.mark.verifies("VER-042.1")
def test_feedback_is_stored_with_the_identity_of_its_result(routes, fb, new_out):
    assert submit(routes, new_out, feedback()) == 201
    # Changing one's answer adds a second event; it must keep the same identity.
    assert submit(routes, new_out, feedback(left=0, edited=True)) == 201

    rows = stored(fb)
    assert len(rows) == 2
    for row in rows:
        assert {k: row[k] for k in IDENTITY} == RESULT


# Values that JSON allows but that identify no result: empty ones, and others than text.
INVALID = {"null": None, "empty": "", "blank": "   ",
           "number": 123, "true": True, "list": ["x"], "object": {"x": "y"}}


@pytest.mark.verifies("VER-042.2")
@pytest.mark.parametrize("value", INVALID.values(), ids=INVALID.keys())
@pytest.mark.parametrize("key", IDENTITY)
def test_feedback_with_an_empty_or_non_text_identity_value_is_rejected(routes, fb, new_out, key, value):
    assert submit(routes, new_out, feedback(**{key: value})) == 400
    assert stored(fb) == []


@pytest.mark.verifies("VER-042.2")
@pytest.mark.parametrize("key", IDENTITY)
def test_feedback_with_a_missing_identity_value_is_rejected(routes, fb, new_out, key):
    payload = {k: v for k, v in feedback().items() if k != key}
    assert submit(routes, new_out, payload) == 400
    assert stored(fb) == []


@pytest.mark.verifies("VER-042.3")
@pytest.mark.parametrize("other", OTHER.values(), ids=OTHER.keys())
def test_feedback_is_returned_only_for_its_own_result(fb, other):
    # The same reader answers both results, differently: neither answer may be taken
    # for a duplicate of the other, or show up under the other result.
    fb.submit_feedback(feedback(RESULT, left=1, right=1))
    fb.submit_feedback(feedback(other, left=-1, right=-1))

    mine = fb.read_feedback(**RESULT, include_users=True)
    theirs = fb.read_feedback(**other, include_users=True)

    assert mine["n_submissions"] == 1
    assert mine["aggregate"]["L"] == {"agree": 1, "unsure": 0, "disagree": 0}
    assert [(u["verdict_L"], u["verdict_R"]) for u in mine["users"]] == [(1, 1)]
    assert theirs["n_submissions"] == 1
    assert theirs["aggregate"]["L"] == {"agree": 0, "unsure": 0, "disagree": 1}
    assert [(u["verdict_L"], u["verdict_R"]) for u in theirs["users"]] == [(-1, -1)]


@pytest.mark.verifies("VER-042.3")
@pytest.mark.parametrize("other", OTHER.values(), ids=OTHER.keys())
def test_the_service_returns_feedback_only_for_its_own_result(routes, new_out, other):
    # The same reader answers both results through the service the viewer uses, then
    # changes the answer for the first. Were the two results confused, the second answer
    # would be refused as a repeat (409), or the change would show up under the other.
    assert submit(routes, new_out, feedback(RESULT, left=1, right=1)) == 201
    assert submit(routes, new_out, feedback(other, left=-1, right=-1)) == 201
    assert submit(routes, new_out, feedback(RESULT, left=0, right=1, edited=True)) == 201

    assert answers(read(routes, new_out, RESULT)) == [("reader-1", 0, 1)]
    assert answers(read(routes, new_out, other)) == [("reader-1", -1, -1)]


@pytest.mark.verifies("VER-042.3")
def test_results_without_feedback_return_none(routes, new_out):
    assert submit(routes, new_out, feedback()) == 201
    for other in OTHER.values():
        data = read(routes, new_out, other)
        assert (data["n_submissions"], data["users"]) == (0, [])


MISSING = object()


@pytest.mark.parametrize("value", [MISSING, *INVALID.values()], ids=["missing", *INVALID.keys()])
@pytest.mark.parametrize("key", IDENTITY)
def test_registering_a_result_needs_its_full_identity(routes, fb, new_out, key, value):
    payload = {k: v for k, v in RESULT.items() if k != key}
    if value is not MISSING:
        payload[key] = value
    out = new_out()
    routes.FeedbackRegisterResult(out, "/feedback/register", method="POST", body=json.dumps(payload))
    assert out.status == 400
    assert registered(fb) == 0
    # The same request with the full identity is accepted, so the count above can fail.
    out = new_out()
    routes.FeedbackRegisterResult(out, "/feedback/register", method="POST", body=json.dumps(RESULT))
    assert out.status == 201
    assert registered(fb) == 1

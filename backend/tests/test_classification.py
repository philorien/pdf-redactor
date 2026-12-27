"""
Classification checks that decide which blocks a show gets to see.

These run without calling Claude: they cover the validation of whatever the
model returns, and the keep/redact decision made from it.
"""

from app.ai_service import _strip_json_from_response, _validate_classification
from app.models import ClassifyResponse


def test_missing_block_ids_become_unclassified():
    result = _validate_classification(
        {"shows": ["Alpha"], "assignments": {"Alpha": [0]}}, {0, 1, 2}
    )
    assert sorted(result.assignments["UNCLASSIFIED"]) == [1, 2]


def test_unknown_block_ids_are_dropped():
    result = _validate_classification(
        {"shows": ["Alpha"], "assignments": {"Alpha": [0, 99]}}, {0}
    )
    assert result.assignments["Alpha"] == [0]


def test_string_block_ids_are_converted_to_ints():
    result = _validate_classification(
        {"shows": ["Alpha"], "assignments": {"Alpha": ["0", "1"]}}, {0, 1}
    )
    assert result.assignments["Alpha"] == [0, 1]


def test_category_keys_always_exist():
    result = _validate_classification({"shows": [], "assignments": {}}, set())
    for key in ("GLOBAL", "GLOBAL_REDACT", "UNCLASSIFIED"):
        assert result.assignments[key] == []


def test_reserved_category_names_are_not_accepted_as_shows():
    result = _validate_classification(
        {
            "shows": ["Alpha", "UNCLASSIFIED", "GLOBAL", "GLOBAL_REDACT"],
            "assignments": {"Alpha": [0], "UNCLASSIFIED": [1]},
        },
        {0, 1},
    )
    assert result.shows == ["Alpha"]


def test_duplicate_show_names_are_collapsed():
    result = _validate_classification(
        {"shows": ["Alpha", "Alpha"], "assignments": {"Alpha": [0]}}, {0}
    )
    assert result.shows == ["Alpha"]


def test_strip_json_handles_fenced_and_bare_responses():
    assert _strip_json_from_response('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert _strip_json_from_response('{"a": 1}') == '{"a": 1}'
    assert _strip_json_from_response("") == "{}"


# ---------------------------------------------------------------------------
# kept_block_ids: the keep/redact decision
# ---------------------------------------------------------------------------


def classification(**assignments) -> ClassifyResponse:
    shows = [k for k in assignments if k not in ("GLOBAL", "GLOBAL_REDACT", "UNCLASSIFIED")]
    return ClassifyResponse(shows=shows, assignments=assignments)


def test_keeps_selected_show_and_global_only():
    c = classification(
        Alpha=[1], Beta=[2], GLOBAL=[0], GLOBAL_REDACT=[3], UNCLASSIFIED=[4]
    )
    assert c.kept_block_ids("Alpha") == {0, 1}
    assert c.kept_block_ids("Beta") == {0, 2}


def test_block_marked_global_and_another_show_is_redacted():
    """The model put block 5 under GLOBAL and Beta. Alpha must not see it."""
    c = classification(Alpha=[1], Beta=[2, 5], GLOBAL=[0, 5])
    assert 5 not in c.kept_block_ids("Alpha")
    assert 5 in c.kept_block_ids("Beta")


def test_block_marked_for_two_shows_is_redacted_from_both():
    c = classification(Alpha=[1, 5], Beta=[2, 5], GLOBAL=[0])
    assert 5 not in c.kept_block_ids("Alpha")
    assert 5 not in c.kept_block_ids("Beta")


def test_block_marked_global_and_global_redact_is_redacted():
    c = classification(Alpha=[1], GLOBAL=[0, 6], GLOBAL_REDACT=[6])
    assert c.kept_block_ids("Alpha") == {0, 1}


def test_block_marked_show_and_unclassified_is_redacted():
    c = classification(Alpha=[1, 7], UNCLASSIFIED=[7])
    assert c.kept_block_ids("Alpha") == {1}

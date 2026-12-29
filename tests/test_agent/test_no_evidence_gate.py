"""bs #72: a find_unique_locator call with no element evidence is refused up front.

Mocked page, no Chromium; the real-DOM proof is test_no_evidence_refused_live.py.

Evidence is an element the index or the point lookup found (a non-empty
``element_data``, filled in by registration.py before the call) or an
``expected_text`` with a non-blank character. Without either the call names no
element, so it is refused, as a rule before the page is touched: no candidate is counted,
no frame is entered, the cascade does not run (one exception: a frame container as the
only element data passes this check and is refused by the cascade itself, before any step).
A row anchor, ``is_collection`` or a candidate locator alone are NOT evidence (owner:
collections get no exception). Point-then-prove D4: a performed step (``IDENTITY_ACTIONS``) or a
single-element locate-only step, with the flag on, is refused only when the point hits no element
either (``pointed_target`` None). A single-element value read (``READ_ACTIONS``, not locate-only)
with a candidate is the one call that touches the page first: its candidate is counted (and read
when it counts 1), and the call goes on only when it names one empty display element
(``empty_named_target``); it then ships from the candidate alone, never from the cascade. Every
other wordless call is refused as before.
"""

import logging
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from browser_service.agent.actions import find_unique_locator_action
from browser_service.locators.smart_locator import find_unique_locator_at_coordinates

CASCADE_RESULT = {"element_id": "elem_1", "found": True, "best_locator": "css=.from-cascade"}

ERROR = (
    "No element evidence: no element_index matched an element and no expected_text was given, "
    "so nothing was checked. Send the element's index, or its visible text as expected_text."
)
FRAME = 'iframe[id="editor-frame"]'


@pytest.fixture
def page():
    """A page that matches nothing but the cascade's answer; the refusal tests assert it is never touched."""
    locator = MagicMock()
    locator.count = AsyncMock(return_value=0)
    # bs #64: the exit counts the string it ships, so the cascade's string counts 1.
    shipped = MagicMock()
    shipped.count = AsyncMock(return_value=1)

    def by_selector(selector):
        return shipped if selector == CASCADE_RESULT["best_locator"] else locator

    root = MagicMock()
    root.locator = MagicMock(side_effect=by_selector)
    pg = MagicMock()
    pg.url = "https://example.com/app"
    pg.locator = MagicMock(side_effect=by_selector)
    pg.frame_locator = MagicMock(return_value=root)
    return pg


@pytest.fixture
def no_target():
    """The point hits nothing an element could be (point-then-prove D4): the refusal stands."""
    target = AsyncMock(return_value=None)
    with patch("browser_service.agent.actions.pointed_target", new=target):
        yield target


@pytest.fixture
def cascade():
    spy = AsyncMock(return_value=dict(CASCADE_RESULT))
    with patch("browser_service.locators.find_unique_locator_at_coordinates", new=spy):
        yield spy


async def _call(page, **kwargs):
    args = {
        "x": 120,
        "y": 340,
        "element_id": "elem_1",
        "element_description": "the status message",
    }
    args.update(kwargs)
    return await find_unique_locator_action(page=page, **args)


REFUSED = [
    pytest.param({}, id="no-data-no-text"),
    pytest.param({"expected_text": "   "}, id="blank-text"),
    pytest.param({"element_data": {}}, id="empty-element-data"),
    pytest.param({"row_anchor_text": "John"}, id="row-anchor-alone"),
    pytest.param({"is_collection": True}, id="collection-alone"),
    pytest.param({"candidate_locator": "id=status"}, id="candidate-alone"),
]


# The calls a pointed target could let through (a performed step, one located element):
# refused all the same when the point hits nothing, body, html or an iframe.
PROVABLE_REFUSED = [
    pytest.param({**p.values[0], "action": "click"}, id=f"click-{p.id}") for p in REFUSED
] + [pytest.param({"action": "get_text", "locate_only": True}, id="locate-only")]


@pytest.mark.parametrize("kwargs", REFUSED)
async def test_call_without_evidence_is_refused_and_the_page_untouched(page, cascade, kwargs):
    result = await _call(page, **kwargs)

    assert result["found"] is False
    assert result["error_type"] == "NoElementEvidence"
    assert result["error"] == ERROR
    assert result["evidence"] == "none"
    assert result["coordinates"] == {"x": 120, "y": 340}
    assert "best_locator" not in result
    page.locator.assert_not_called()
    page.frame_locator.assert_not_called()
    cascade.assert_not_called()


@pytest.mark.parametrize("kwargs", PROVABLE_REFUSED)
async def test_provable_call_is_refused_when_the_point_hits_nothing(
    page, cascade, no_target, kwargs
):
    result = await _call(page, **kwargs)

    no_target.assert_awaited_once_with(page, None, None, False, (120, 340))
    assert result["found"] is False
    assert result["error_type"] == "NoElementEvidence"
    assert result["error"] == ERROR
    assert result["evidence"] == "none"
    assert result["coordinates"] == {"x": 120, "y": 340}
    assert "best_locator" not in result
    page.locator.assert_not_called()
    page.frame_locator.assert_not_called()
    cascade.assert_not_called()


async def test_the_refusal_is_logged_as_one_signal_line(page, cascade, caplog):
    with caplog.at_level(logging.INFO, logger="browser_service.agent.actions"):
        await _call(page, candidate_locator="id=status")

    lines = [m for m in caplog.messages if "signal: no-evidence-refused" in m]
    assert lines == [
        "   ⛔ NO EVIDENCE: elem_1 'the status message' at (120, 340), candidate='id=status' "
        "— no element data and no expected text; refused (signal: no-evidence-refused)"
    ]


async def test_point_target_lets_evidence_less_call_proceed(page, cascade, caplog):
    """D4: no index data and no text, but the point hits an element: a performed step goes on
    (Task 4's identity gate proves its result)."""
    hit = object()
    target = AsyncMock(return_value=hit)
    with (
        patch("browser_service.agent.actions.pointed_target", new=target),
        caplog.at_level(logging.INFO, logger="browser_service.agent.actions"),
    ):
        result = await _call(
            page, candidate_locator="id=status", action="click", pointed_by_index=False
        )

    target.assert_awaited_once_with(page, None, None, False, (120, 340))
    assert page.locator.call_args_list[0] == call("id=status")  # the candidate was counted
    cascade.assert_called_once()
    assert "evidence" not in result
    assert [m for m in caplog.messages if "signal: no-evidence" in m] == [
        "   🎯 NO EVIDENCE BUT A TARGET: elem_1 'the status message' at (120, 340) — no element "
        "data and no expected text, but the point hits an element; continuing "
        "(signal: no-evidence-point-target)"
    ]


async def test_locate_only_step_with_a_target_proceeds(page, cascade):
    """The d09 shape: a wordless hover (a locate-only get_text) on a pointed target goes on."""
    target = AsyncMock(return_value=object())
    with patch("browser_service.agent.actions.pointed_target", new=target):
        result = await _call(page, action="get_text", locate_only=True)

    target.assert_awaited_once()
    cascade.assert_called_once()
    assert "evidence" not in result


@pytest.mark.parametrize(
    "kwargs, counted",
    [
        pytest.param({"action": "get_text"}, True, id="value-read"),
        pytest.param({"action": "get_attribute"}, True, id="attribute-read"),
        pytest.param({"action": "select"}, False, id="select"),
        pytest.param(
            {"action": "get_text", "locate_only": True, "is_collection": True},
            False,
            id="locate-only-collection",
        ),
        pytest.param({"action": None, "locate_only": True}, False, id="flag-off"),
    ],
)
async def test_wordless_call_no_later_check_proves_is_refused_even_on_a_target(
    page, cascade, kwargs, counted
):
    """Value reads keep bs #72's refusal unless the candidate names one empty element, or names
    nothing (it counts 0 here) and an empty display lies under the point (none does); so do select steps, locate-only collections (no gate, no verifier) and every
    step with the flag off. The hit-test is not even run."""
    target = AsyncMock(return_value=object())
    with patch("browser_service.agent.actions.pointed_target", new=target):
        result = await _call(page, candidate_locator="id=status", **kwargs)

    assert result["error_type"] == "NoElementEvidence"
    assert result["evidence"] == "none"
    target.assert_not_awaited()
    if counted:
        # once as a named target, once more before the point may stand in for it
        assert page.locator.call_args_list == [call("id=status")] * 2
    else:
        page.locator.assert_not_called()
    cascade.assert_not_called()


# --- an empty named target: a wordless read whose candidate names one empty element (d21) ---


@pytest.mark.parametrize(
    "frame, text",
    [
        pytest.param(None, None, id="page"),
        pytest.param(FRAME, None, id="frame"),
        pytest.param(None, "   ", id="blank-text"),
    ],
)
async def test_a_wordless_read_whose_candidate_names_no_empty_element_is_refused(
    page, cascade, caplog, frame, text
):
    empty = AsyncMock(return_value=False)
    by_point = AsyncMock(return_value=None)  # nor is an empty display under the point
    with (
        patch("browser_service.agent.actions.empty_named_target", new=empty),
        patch("browser_service.agent.actions.empty_point_address", new=by_point),
        caplog.at_level(logging.INFO, logger="browser_service.agent.actions"),
    ):
        result = await _call(
            page,
            candidate_locator="id=status",
            action="get_text",
            iframe_context=frame,
            expected_text=text,
        )

    root = page.frame_locator.return_value if frame else page
    empty.assert_awaited_once_with(root, "id=status")
    by_point.assert_awaited_once_with(page, frame, "id=status", (120, 340))
    assert result["error_type"] == "NoElementEvidence"
    assert result["error"] == ERROR
    assert result["evidence"] == "none"
    assert "empty_named_read" not in result
    page.locator.assert_not_called()
    cascade.assert_not_called()
    assert [m for m in caplog.messages if "signal: no-evidence" in m] == [
        "   ⛔ NO EVIDENCE: elem_1 'the status message' at (120, 340), candidate='id=status' "
        "— no element data and no expected text; refused (signal: no-evidence-refused)"
    ]


async def test_an_empty_named_target_the_candidate_does_not_ship_never_reaches_the_cascade(
    page, cascade, caplog
):
    """The gate lets it through, the candidate counts 0 by the time it is validated: the
    cascade would ship whatever lies under the point, so the call is refused as bs #72."""
    empty = AsyncMock(return_value=True)
    with (
        patch("browser_service.agent.actions.empty_named_target", new=empty),
        caplog.at_level(logging.INFO, logger="browser_service.agent.actions"),
    ):
        result = await _call(page, candidate_locator="id=status", action="get_text")

    empty.assert_awaited_once_with(page, "id=status")
    assert page.locator.call_args_list == [call("id=status")]  # the candidate was counted
    assert result["found"] is False
    assert result["error_type"] == "NoElementEvidence"
    assert result["error"] == ERROR
    assert result["evidence"] == "none"
    assert "empty_named_read" not in result
    cascade.assert_not_called()
    assert [m for m in caplog.messages if "signal: no-evidence" in m] == [
        "   🎯 NO EVIDENCE BUT AN EMPTY NAMED TARGET: elem_1 'the status message' — candidate "
        "'id=status' names one empty element; only the candidate may ship and only on the "
        "verifier's match (signal: no-evidence-empty-named)",
        "   ⛔ NO EVIDENCE: elem_1 — the empty named candidate did not ship; the cascade is not "
        "run (signal: no-evidence-empty-named-not-shipped)",
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"action": "get_text", "locate_only": True}, id="locate-only"),
        pytest.param({"action": "get_text", "is_collection": True}, id="collection"),
        pytest.param({"action": None}, id="flag-off"),
        pytest.param({"action": "click"}, id="click"),
        pytest.param({"action": "select"}, id="select"),
        pytest.param({"action": "get_text", "expected_text": "5"}, id="expected-text"),
        pytest.param({"action": "get_text", "element_data": {"tagName": "div"}}, id="element-data"),
        pytest.param({"action": "get_text", "candidate_locator": None}, id="no-candidate"),
    ],
)
async def test_out_of_scope_calls_never_ask_for_an_empty_named_target(
    page, cascade, no_target, kwargs
):
    empty = AsyncMock(return_value=True)
    by_point = AsyncMock(return_value=None)
    with (
        patch("browser_service.agent.actions.empty_named_target", new=empty),
        patch("browser_service.agent.actions.empty_point_address", new=by_point),
    ):
        result = await _call(page, **{"candidate_locator": "id=status", **kwargs})

    empty.assert_not_awaited()
    # a value read without a candidate is the one of these the point may answer
    assert by_point.await_count == (kwargs == {"action": "get_text", "candidate_locator": None})
    assert "empty_named_read" not in result


async def test_expected_text_is_evidence_and_the_candidate_is_counted(page, cascade):
    result = await _call(page, expected_text="Submit", candidate_locator="id=submit")

    # got past the rule: the candidate was counted, then the string the cascade ships (bs #64)
    assert page.locator.call_args_list == [call("id=submit"), call("css=.from-cascade")]
    cascade.assert_called_once()  # count 0, so the cascade carries on
    assert "evidence" not in result


async def test_expected_text_alone_reaches_the_cascade(page, cascade):
    result = await _call(page, expected_text="Submit")

    cascade.assert_called_once()
    assert "evidence" not in result


async def test_element_data_is_evidence(page, cascade):
    result = await _call(page, element_data={"tagName": "button", "id": "submit"})

    cascade.assert_called_once()
    assert cascade.call_args.kwargs["element_data"] == {"tagName": "button", "id": "submit"}
    assert "evidence" not in result


async def test_element_data_found_in_a_frame_is_evidence(page, cascade):
    """The in-frame lookup fills element_data too; such a call must not be refused."""
    result = await _call(
        page,
        element_data={"tagName": "p", "id": ""},
        iframe_context=FRAME,
        candidate_locator="p[contenteditable='true']",
    )

    page.frame_locator.assert_called_with(FRAME)  # the candidate was counted inside the frame
    cascade.assert_called_once()
    assert "evidence" not in result


# --- the frame container: evidence at the action's top check, not in the cascade (review I1) ---
# The point lookup can hand over the <iframe> node itself. The candidate block may use it (the
# identity check compares against it), so the top check lets the call through; the cascade drops
# it and, with no text, refuses before any step ships what lies under the point.

CONTAINER = {"tagName": "iframe", "id": "editor-frame"}


async def _cascade_call(page, **kwargs):
    args = {
        "x": 120,
        "y": 340,
        "element_id": "elem_1",
        "element_description": "the status message",
        "search_context": page.frame_locator(FRAME),
        "iframe_context": FRAME,
    }
    args.update(kwargs)
    return await find_unique_locator_at_coordinates(page=page, **args)


async def test_the_action_lets_the_frame_container_through_and_the_cascade_refuses_it(page):
    result = await _call(page, element_data=CONTAINER, iframe_context=FRAME)

    assert result["found"] is False
    assert result["error_type"] == "NoElementEvidence"
    assert result["error"] == ERROR
    assert result["evidence"] == "none"
    page.locator.assert_not_called()  # no step ran against the page


async def test_the_cascade_refuses_a_dropped_frame_container_without_text(page, caplog):
    root = page.frame_locator.return_value
    with caplog.at_level(logging.INFO, logger="browser_service.locators.smart_locator"):
        result = await _cascade_call(page, element_data=CONTAINER)

    assert result["found"] is False
    assert result["error_type"] == "NoElementEvidence"
    assert result["error"] == ERROR
    assert result["evidence"] == "none"
    assert result["coordinates"] == {"x": 120, "y": 340}
    assert "approach_metrics" not in result
    page.locator.assert_not_called()
    root.locator.assert_not_called()
    assert [m for m in caplog.messages if "signal: no-evidence-refused" in m] == [
        "   ⛔ NO EVIDENCE: elem_1 'the status message' at (120, 340) — no element data and no "
        "expected text after the iframe reset; refused (signal: no-evidence-refused)"
    ]


@pytest.mark.parametrize("text", [None, "", "   "])
async def test_blank_text_is_no_text_for_the_cascade_rule(page, text):
    result = await _cascade_call(page, element_data=CONTAINER, expected_text=text)
    assert result["evidence"] == "none"


async def test_a_dropped_frame_container_with_text_is_not_refused(page, caplog):
    builder = "browser_service.locators.pointed_address."
    with (
        patch(builder + "pointed_address", AsyncMock(return_value=(None, ""))),
        patch(builder + "worded_address", AsyncMock(return_value=None)),
        patch(
            "browser_service.locators.smart_locator._nothing_found",
            AsyncMock(return_value=("", {})),
        ),
        caplog.at_level(logging.INFO, logger="browser_service.locators.smart_locator"),
    ):
        result = await _cascade_call(page, element_data=CONTAINER, expected_text="Synced")

    assert "evidence" not in result
    assert [m for m in caplog.messages if "signal: no-evidence-refused" in m] == []


async def test_an_iframe_node_without_a_frame_is_not_dropped_and_not_refused(page):
    step0 = AsyncMock(return_value={"found": True, "best_locator": "css=iframe#editor-frame"})
    with patch(
        "browser_service.locators.smart_locator._generate_locators_from_element_data", new=step0
    ):
        result = await _cascade_call(page, element_data=CONTAINER, iframe_context=None)

    step0.assert_awaited_once()
    assert result["found"] is True
    assert "evidence" not in result


async def test_a_parked_candidate_survives_the_cascade_refusal():
    """E2: a demoted candidate is the last resort; a no-evidence cascade answer is a not-found
    answer, so the candidate is returned as before."""
    from tests.test_agent.test_action_fit_actions import (
        CANDIDATE,
        SEARCH_TEXT,
        FakeLocator,
        FakePage,
        _pointed_element_proven,
    )

    refusal = {
        "found": False,
        "error": ERROR,
        "error_type": "NoElementEvidence",
        "evidence": "none",
    }
    cascade = AsyncMock(return_value=refusal)
    with (
        patch("browser_service.locators.find_unique_locator_at_coordinates", new=cascade),
        patch(
            "browser_service.agent.actions.check_action_fit",
            new=AsyncMock(return_value="<div> cannot be filled"),
        ),
        _pointed_element_proven(),  # the fake page cannot be hit-tested
    ):
        out = await find_unique_locator_action(
            x=100,
            y=100,
            element_id="elem_1",
            element_description="the search input box",
            expected_text=SEARCH_TEXT,
            candidate_locator=CANDIDATE,
            page=FakePage({CANDIDATE: FakeLocator(1)}),
            action="input",
        )

    assert out["best_locator"] == CANDIDATE
    assert out["action_fit"] == "misfit"


async def test_fit_mode_refusal_is_logged_once_and_the_cascade_runs_once(page, caplog):
    """Fit mode (an action is given) re-runs today's cascade when nothing was found; a refusal
    is not a miss, so it must not run again (the signal is counted)."""
    runs = []

    async def cascade(**kwargs):
        runs.append(kwargs["action"])
        return await find_unique_locator_at_coordinates(**kwargs)

    with (
        patch("browser_service.locators.find_unique_locator_at_coordinates", new=cascade),
        caplog.at_level(logging.INFO),
    ):
        result = await _call(page, element_data=CONTAINER, iframe_context=FRAME, action="get_text")

    assert result["evidence"] == "none"
    assert runs == ["get_text"]
    assert len([m for m in caplog.messages if "signal: no-evidence-refused" in m]) == 1

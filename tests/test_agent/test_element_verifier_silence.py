"""Point-then-prove D6 (the silence rule) and the D4 amendment (point-only picks), stub verifier.

A ``skipped`` first answer is asked once more on a picture-only pick (bs #97, unchanged), on a
performed step (``IDENTITY_ACTIONS``) and on a point-only pick, when facts were read. After two
silences a picture-only pick is refused; a performed step ships only when the agent's own words
occur in its facts AND it holds no other control (``count_inner_controls``). A point-only pick (a
locate-only step the point alone found: no element data, no words) ships only on a "match";
anything else, the verifier off included, is refused like a mismatch. Reads, selects, worded
locate-only steps and the flag off keep 615c9e7's rules (R11), except bs #114: a locator the
verifier called a mismatch for that element ships again only on an answer (the end of this file).

Harness: test_element_verifier_wiring.py's ``_run`` (the real registered handler, the engine and
Playwright faked); ``count_inner_controls`` is patched at registration's seam. The real-DOM count
is pinned in tests/test_locators/test_pointed_identity_fixtures.py.
"""

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from browser_use.agent.service import Agent
from browser_use.agent.views import ActionResult

from browser_service.agent import element_verifier
from browser_service.config import config
from browser_service.locators import pointed_identity
from tests.test_agent.test_element_verifier_wiring import (
    CLICK,
    FACTS,
    FOUND,
    GRAPHIC_FACTS,
    LLM,
    LOGGER,
    QUERY,
    REASON,
    _run,
    _shipped,
)
from tests.test_agent.test_no_evidence_gate import _call, cascade, page
from tests.test_agent.test_vision_escalation import FakeAgent, FakeBrowserSession

COUNT = "browser_service.agent.registration.count_inner_controls"
SILENT = ("skipped", "timeout")
WORDS = {"expected_text": "  sign   IN "}  # FACTS' text, other case and spacing
HOVER = {
    "id": "elem_2",
    "action": "get_text",
    "value": "",
    "description": "the avatar to hover",
    "locate_only": True,
}
RETRY = "find_unique_locator again"


def _refused(result):
    assert RETRY in result.error
    assert result.metadata["found"] is False
    assert result.metadata["best_locator"] is None
    assert result.metadata["include_screenshot"] is True


async def _silent(count, verdicts=(SILENT, SILENT), calls=("elem_1",), **kw):
    with patch(COUNT, new=count):
        return await _run(list(calls), verdicts, **kw)


async def _hover(verdicts=(), calls=("elem_2",), **kw):
    """A point-only pick: a locate-only step, no index data (empty selector map), no words."""
    with patch.object(config.locator, "enable_action_fit", True):
        return await _run(list(calls), verdicts, elements=(HOVER,), **kw)


# ---- D6: the re-ask and the silence rule ------------------------------------------------------


async def test_worded_pick_skipped_then_match_ships(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (result,), m = await _run(["elem_1"], [SILENT, "match"])
    _shipped(result)
    m.interaction.assert_awaited_once()
    assert m.verify.await_count == 2
    assert m.verify.await_args_list[0] == m.verify.await_args_list[1]
    assert "(signal: element-verifier-silent-reask)" in caplog.text
    assert "(signal: element-verifier-graphic-reask)" not in caplog.text


async def test_silent_twice_words_agree_no_inner_control_ships(caplog):
    count = AsyncMock(return_value=0)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (result,), m = await _silent(count, extra=WORDS)
    _shipped(result)
    m.interaction.assert_awaited_once()
    assert m.verify.await_count == 2
    # counted on the same Locator the facts were read from
    count.assert_awaited_once_with("locator(css=#pick)")
    m.read.assert_awaited_once_with("locator(css=#pick)", own=False, around="")
    assert "(signal: element-verifier-silent-words-agree)" in caplog.text
    assert "silent-words-refused" not in caplog.text
    assert "Sign in" not in caplog.text  # no fact logged


async def test_silent_twice_root_container_refused(caplog):
    count = AsyncMock(return_value=3)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (first, second), m = await _silent(
            count, (SILENT,) * 4, calls=("elem_1", "elem_1"), extra=WORDS
        )
    _refused(first)
    assert "3 other controls" in first.error
    assert "timeout" not in first.error  # a skip reason is no judgement
    assert "NOT FOUND" in second.extracted_content and second.error is None
    m.interaction.assert_not_awaited()
    assert "(signal: element-verifier-silent-words-refused)" in caplog.text
    assert "(signal: element-verifier-retry)" in caplog.text
    assert "(signal: element-verifier-not-found)" in caplog.text
    assert "silent-words-agree" not in caplog.text


@pytest.mark.parametrize(
    "extra",
    [{"expected_text": "Checkout"}, None, {"expected_text": "  "}],
    ids=["other", "none", "blank"],
)
async def test_silent_twice_words_disagree_refused(extra, caplog):
    count = AsyncMock(return_value=0)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (first,), m = await _silent(count, extra=extra)
    _refused(first)
    count.assert_not_awaited()  # words first: no page read when they disagree
    m.interaction.assert_not_awaited()
    assert "(signal: element-verifier-silent-words-refused)" in caplog.text


async def test_graphic_silent_twice_refused(caplog):
    """bs #97 unchanged, and it wins over the silence rule even where the words would agree."""
    facts = {**GRAPHIC_FACTS, "item_text": "Sign in"}
    count = AsyncMock(return_value=0)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (first,), m = await _silent(count, extra=WORDS, read_facts=AsyncMock(return_value=facts))
    _refused(first)
    assert "could not confirm it is the element the step means" in first.error
    count.assert_not_awaited()
    assert "(signal: element-verifier-graphic-reask)" in caplog.text
    assert "(signal: element-verifier-skipped-graphic-refused)" in caplog.text
    assert "silent-reask" not in caplog.text and "silent-words" not in caplog.text


def test_words_agree_unit():
    agree = element_verifier.words_agree
    assert agree("Buy  MILK", {"item_text": "buy milk Walk the dog"})
    assert agree(" sign\nin ", {"tag": "a", "text": "Sign   in"})
    for key in ("text", "label", "aria_label", "title", "placeholder", "item_text"):
        assert agree("Search", {key: "search"}), key
    assert not agree("Search", {"row_text": "Search", "id": "search", "column_header": "Search"})
    assert not agree(None, FACTS)
    assert not agree("   ", FACTS)
    assert not agree("Sign in", None)
    assert not agree("Sign in", {})


async def test_verifier_off_path_unchanged(caplog):
    count = AsyncMock(return_value=3)
    worded_hover = {**HOVER, "id": "elem_1"}
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (click,), c = await _silent(count, (), verifier_llm=None)
        with patch.object(config.locator, "enable_action_fit", True):
            (hover,), h = await _silent(
                count,
                (),
                verifier_llm=None,
                elements=(worded_hover,),
                extra={"expected_text": "Me"},
            )
    _shipped(click)
    _shipped(hover)
    for m in (c, h):
        m.read.assert_not_awaited()
        m.verify.assert_not_awaited()
        m.interaction.assert_awaited_once()
    count.assert_not_awaited()
    assert "element-verifier" not in caplog.text


async def test_facts_unavailable_ships_as_today(caplog):
    count = AsyncMock(return_value=3)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (result,), m = await _silent(
            count, [("skipped", "no facts")], read_facts=AsyncMock(return_value=None)
        )
    _shipped(result)
    m.verify.assert_awaited_once()  # no re-ask: verify_pick makes no model call without facts
    count.assert_not_awaited()
    assert "silent-reask" not in caplog.text and "silent-words" not in caplog.text


async def test_silent_twice_label_wrapping_its_checkbox_ships(caplog):
    check = {"id": "elem_1", "action": "check", "value": "", "description": "the I agree box"}
    facts = {"tag": "label", "text": "I agree to the terms"}
    count = AsyncMock(return_value=0)  # the real count of a label around its own checkbox: fixtures
    engine = {**FOUND, "best_locator": "css=label.agree"}
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (result,), m = await _silent(
            count,
            elements=(check,),
            engines=[engine],
            read_facts=AsyncMock(return_value=facts),
            extra={"expected_text": "I agree"},
        )
    _shipped(result, "css=label.agree")
    count.assert_awaited_once_with("locator(css=label.agree)")
    assert "(signal: element-verifier-silent-words-agree)" in caplog.text


# ---- bs #114: silence never overrules a "mismatch" the verifier gave the same pick -------------

AFTER_MISMATCH = "(signal: element-verifier-silent-after-mismatch-refused)"
OTHER = {**FOUND, "best_locator": "css=#other"}
NOT_ON_IT = "Do not perform this step's action on it."


def _retried_without_error(result):
    """An uncounted refusal: the retry text and the screenshot, but no error."""
    assert result.error is None
    assert RETRY in result.extracted_content
    assert result.metadata["found"] is False
    assert result.metadata["best_locator"] is None
    assert result.metadata["include_screenshot"] is True


async def _mismatch_then_silent_twice():
    with patch(COUNT, new=AsyncMock(return_value=0)):
        (first, second), _ = await _run(
            ["elem_1", "elem_1"], [("mismatch", REASON), SILENT, SILENT], extra=WORDS
        )
    return first, second


async def test_an_uncounted_refusal_returns_no_error():
    """browser-use counts an error result as an agent failure and 5 in a row end the run
    (max_failures); an uncounted refusal can repeat without bound, so it carries no error."""
    _, second = await _mismatch_then_silent_twice()
    _retried_without_error(second)


async def test_a_counted_first_refusal_keeps_its_error():
    (first,), _ = await _run(["elem_1"], [("mismatch", REASON)])
    _refused(first)
    assert first.error == first.extracted_content
    assert NOT_ON_IT not in first.extracted_content


async def test_an_uncounted_refusal_of_a_performed_step_says_not_to_perform_it():
    """Without an error browser-use runs the actions the agent queued after this call."""
    first, second = await _mismatch_then_silent_twice()
    assert second.extracted_content.endswith(NOT_ON_IT)
    assert NOT_ON_IT not in first.extracted_content


async def test_silent_twice_on_a_locator_judged_mismatch_is_refused(caplog):
    count = AsyncMock(return_value=0)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (first, second), m = await _silent(
            count, [("mismatch", REASON), SILENT, SILENT], calls=("elem_1", "elem_1"), extra=WORDS
        )
    _refused(first)
    _retried_without_error(second)
    assert "NOT FOUND" not in second.extracted_content
    count.assert_not_awaited()  # refused before the words check
    m.interaction.assert_not_awaited()
    assert m.verify.await_count == 3
    line = next(msg for msg in caplog.messages if AFTER_MISMATCH in msg)
    assert "elem_1" in line and "css=#pick" in line
    assert "silent-words-agree" not in caplog.text


async def test_the_refusal_after_a_mismatch_is_not_counted(caplog):
    """Owner, 17 Dec: it neither adds to the rejections nor ends the element."""
    count = AsyncMock(return_value=0)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        results, m = await _silent(
            count,
            [("mismatch", REASON), SILENT, SILENT, SILENT, SILENT, ("mismatch", REASON)],
            calls=("elem_1",) * 4,
            extra=WORDS,
            engines=[FOUND, FOUND, FOUND, OTHER],
        )
    _refused(results[0])
    for refused in results[1:3]:
        _retried_without_error(refused)
    for refused in results[:3]:
        assert "NOT FOUND" not in refused.extracted_content
    assert caplog.text.count(AFTER_MISMATCH) == 2
    assert "NOT FOUND" in results[3].extracted_content and results[3].error is None
    assert "after 2 rejections (signal: element-verifier-not-found)" in caplog.text
    m.interaction.assert_not_awaited()


async def test_silent_twice_on_a_new_locator_after_a_mismatch_ships(caplog):
    count = AsyncMock(return_value=0)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (first, second), m = await _silent(
            count,
            [("mismatch", REASON), SILENT, SILENT],
            calls=("elem_1", "elem_1"),
            extra=WORDS,
            engines=[FOUND, OTHER],
        )
    _refused(first)
    _shipped(second, "css=#other")
    count.assert_awaited_once_with("locator(css=#other)")
    assert "(signal: element-verifier-silent-words-agree)" in caplog.text
    assert AFTER_MISMATCH not in caplog.text


async def test_a_mismatch_on_one_element_leaves_another_elements_pick_alone(caplog):
    other_click = {**CLICK, "id": "elem_2", "description": "the Sign In link in the footer"}
    count = AsyncMock(return_value=0)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (first, second), m = await _silent(
            count,
            [("mismatch", REASON), SILENT, SILENT],
            calls=("elem_1", "elem_2"),
            extra=WORDS,
            elements=(CLICK, other_click),
        )
    _refused(first)
    _shipped(second)
    assert "(signal: element-verifier-silent-words-agree)" in caplog.text
    assert AFTER_MISMATCH not in caplog.text


# A refusal without an error must still stop the actions the agent queued after this call (CodeRabbit,
# PR #115): browser-use's multi_act stops a queue after an action whose terminates_sequence is True, and
# counts no failure for it (an error does both).


def _stops_queue(agent):
    return agent.tools.registry.registry.actions["find_unique_locator"].terminates_sequence


async def test_an_uncounted_refusal_stops_the_queued_actions():
    agent = FakeAgent()
    with patch(COUNT, new=AsyncMock(return_value=0)):
        await _run(
            ["elem_1", "elem_1"], [("mismatch", REASON), SILENT, SILENT], agent=agent, extra=WORDS
        )
    assert _stops_queue(agent) is True


async def test_a_shipped_pick_after_a_refusal_lets_the_queued_actions_run():
    agent = FakeAgent()
    other_click = {**CLICK, "id": "elem_2", "description": "the Sign In link in the footer"}
    with patch(COUNT, new=AsyncMock(return_value=0)):
        (*_, shipped), _ = await _run(
            ["elem_1", "elem_1", "elem_2"],
            [("mismatch", REASON), SILENT, SILENT, "match"],
            agent=agent,
            extra=WORDS,
            elements=(other_click, CLICK),  # behind the refused click it would be held back
        )
    _shipped(shipped)
    assert _stops_queue(agent) is False


async def test_a_not_found_result_stops_the_queued_actions():
    agent = FakeAgent()
    (_, second), _ = await _run(
        ["elem_1", "elem_1"], [("mismatch", REASON), ("mismatch", REASON)], agent=agent
    )
    assert "NOT FOUND" in second.extracted_content and second.error is None
    assert _stops_queue(agent) is True


async def test_every_result_but_a_shipped_pick_stops_the_queued_actions():
    """Stopped by default: a re-query the verifier judged different keeps the earlier locator, no error."""
    agent = FakeAgent()
    (first, second), _ = await _run(
        ["elem_1", "elem_1"], ["match", ("mismatch", REASON)], agent=agent, engines=[FOUND, OTHER]
    )
    _shipped(first)
    assert second.error is None and "Locator: css=#pick" in second.extracted_content
    assert _stops_queue(agent) is True


def _in_multi_act(ran):
    """A ``_run`` hook: its last call runs inside browser-use's own Agent.multi_act, queued before a
    probe action on the same Tools, so the real handler runs through the real Tools.act. ``ran``
    records the probe. Returns find_unique_locator's ActionResult."""

    async def last(agent, params):
        @agent.tools.registry.action("Record that it ran.")
        async def probe():
            ran.append("probe")
            return ActionResult()

        session = FakeBrowserSession()
        session._cached_browser_state_summary = None
        stub = SimpleNamespace(
            browser_session=session,
            browser_profile=SimpleNamespace(wait_between_actions=0),
            tools=agent.tools,
            _check_stop_or_pause=AsyncMock(),
            _log_action=AsyncMock(),
            _demo_mode_log=AsyncMock(),
            file_system=None,
            settings=SimpleNamespace(page_extraction_llm=None),
            sensitive_data=None,
            available_file_paths=None,
            extraction_schema=None,
            state=SimpleNamespace(n_steps=1),
            logger=logging.getLogger("multi_act"),
        )
        # browser-use's ActionModel as multi_act and Tools.act read it: {action name: params}
        queue = [
            SimpleNamespace(model_dump=lambda a=a, **_: a)
            for a in ({"find_unique_locator": params}, {"probe": {}})
        ]
        results = await Agent.multi_act(stub, queue)
        return results[0]

    return last


@pytest.mark.parametrize(
    ("calls", "verdicts", "engines", "ran"),
    [
        (2, [("mismatch", REASON), SILENT, SILENT], None, []),
        (2, ["match", ("mismatch", REASON)], [FOUND, OTHER], []),
        (1, [SILENT, SILENT], None, ["probe"]),
    ],
    ids=["uncounted-refusal-stops-it", "kept-earlier-locator-stops-it", "shipped-pick-runs-it"],
)
async def test_browser_use_runs_the_queued_action_only_after_a_shipped_pick(
    calls, verdicts, engines, ran
):
    probe_ran = []
    with patch(COUNT, new=AsyncMock(return_value=0)):
        results, m = await _run(
            ["elem_1"] * calls,
            verdicts,
            engines=engines,
            extra=WORDS,
            last=_in_multi_act(probe_ran),
        )
    assert results[-1].error is None
    assert m.verify.await_count == len(verdicts)  # the real handler ran inside multi_act
    assert probe_ran == ran


# ---- ruling 7: a count that cannot be read is not 0 -------------------------------------------


@pytest.mark.parametrize(
    "count",
    [
        AsyncMock(side_effect=RuntimeError("detached")),
        AsyncMock(return_value=None),
        AsyncMock(return_value="0"),
    ],
    ids=["raises", "none", "string"],
)
async def test_unreadable_count_is_refused_not_shipped(count, caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (first,), m = await _silent(count, extra=WORDS)
    _refused(first)
    m.interaction.assert_not_awaited()
    assert "(signal: element-verifier-silent-words-refused)" in caplog.text
    assert "the pick ships as today" not in caplog.text


# ---- R11: the non-graphic re-ask and the silence rule are for performed steps only ------------

READ_1 = {"id": "elem_1", "action": "get_text", "value": "", "description": "the product name"}
SELECT = {"id": "elem_1", "action": "select", "value": "Blue", "description": "the colour list"}
WORDED_HOVER = {**HOVER, "id": "elem_1"}


@pytest.mark.parametrize(
    ("elements", "extra", "fit"),
    [
        ((READ_1,), None, True),
        ((SELECT,), WORDS, True),
        ((WORDED_HOVER,), {"expected_text": "Account"}, True),
        ((CLICK,), WORDS, False),
    ],
    ids=["read-no-words", "select", "worded-hover", "flag-off"],
)
async def test_out_of_scope_silence_ships_with_one_ask(elements, extra, fit, caplog):
    """Reads, selects, worded locate-only steps and the flag off keep 615c9e7's rule: only a
    picture is asked again, and a silent answer ships (a count of 3 would refuse a click)."""
    count = AsyncMock(return_value=3)
    with (
        caplog.at_level(logging.INFO, logger=LOGGER),
        patch.object(config.locator, "enable_action_fit", fit),
    ):
        (result,), m = await _silent(count, elements=elements, extra=extra)
    _shipped(result)
    m.verify.assert_awaited_once()
    count.assert_not_awaited()
    assert "silent-reask" not in caplog.text and "silent-words" not in caplog.text


@pytest.mark.parametrize("second", ["match", SILENT], ids=["then-match", "silent-twice"])
async def test_point_only_silence_is_asked_once_more_and_needs_a_match(second, caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (first,), m = await _hover([SILENT, second])
    assert m.verify.await_count == 2
    assert "(signal: element-verifier-silent-reask)" in caplog.text
    assert "silent-words" not in caplog.text
    if second == "match":
        _shipped(first)
    else:
        _refused(first)
        assert "(signal: element-verifier-point-only-refused)" in caplog.text


# ---- the D4 amendment: a point-only pick ships only on "match" -------------------------------


async def test_point_only_hover_match_ships(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (result,), m = await _hover(["match"])
    _shipped(result)
    m.verify.assert_awaited_once_with(LLM, QUERY, HOVER["description"], "locate", FACTS)
    assert "point-only-refused" not in caplog.text


async def test_point_only_hover_unsure_refused(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (first, second), m = await _hover(
            [("unsure", "an avatar, but which one")] * 2, calls=("elem_2", "elem_2")
        )
    _refused(first)
    assert "an avatar, but which one" in first.error  # the model's own judgement is kept
    assert "NOT FOUND" in second.extracted_content and second.error is None
    assert second.metadata["found"] is False
    assert "(signal: element-verifier-point-only-refused)" in caplog.text
    assert "(signal: element-verifier-not-found)" in caplog.text


async def test_point_only_hover_facts_unavailable_refused(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (first,), m = await _hover(
            [("skipped", "no facts")], read_facts=AsyncMock(return_value=None)
        )
    _refused(first)
    assert "no facts" not in first.error
    m.verify.assert_awaited_once()
    assert "(signal: element-verifier-point-only-refused)" in caplog.text


async def test_point_only_upload_not_asked_refused(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (first,), m = await _hover(engines=[{**FOUND, "element_type": "file-upload"}])
    _refused(first)
    m.read.assert_not_awaited()
    m.verify.assert_not_awaited()
    assert "(signal: element-verifier-not-asked)" in caplog.text
    assert "(signal: element-verifier-point-only-refused)" in caplog.text


async def test_point_only_with_verifier_off_refused(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (first, second), m = await _hover(calls=("elem_2", "elem_2"), verifier_llm=None)
    _refused(first)
    assert "NOT FOUND" in second.extracted_content and second.error is None
    m.read.assert_not_awaited()
    m.verify.assert_not_awaited()
    assert "(signal: element-verifier-point-only-refused)" in caplog.text
    assert "(signal: element-verifier-not-found)" in caplog.text


async def test_worded_hover_unsure_still_ships(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (result,), m = await _hover(["unsure"], extra={"expected_text": "Account"})
    _shipped(result)
    assert "point-only-refused" not in caplog.text


@pytest.mark.parametrize("where", ["verify", "read", "count"])
async def test_point_only_exception_returns_the_retry(where, caplog):
    """Ruling 6: an error anywhere in the verifier step refuses a point-only pick, as a returned
    result; the outer fail-open never ships it."""
    boom = AsyncMock(side_effect=RuntimeError("boom"))
    kw = {"read_facts": boom} if where == "read" else {}
    # "verify": no verdict queued, so the verify_pick stub raises when it is called
    verdicts = () if where == "verify" else (SILENT, SILENT)
    with caplog.at_level(logging.INFO, logger=LOGGER), patch(COUNT, new=boom):
        (first,), m = await _hover(verdicts, **kw)
    if where == "verify":
        m.verify.assert_awaited_once()
    _refused(first)
    m.interaction.assert_not_awaited()
    assert "(signal: element-verifier-point-only-refused)" in caplog.text
    assert "the pick ships as today" not in caplog.text


async def test_point_only_requery_with_the_accepted_locator_ships(caplog):
    """Ruling 4: that locator was already accepted."""
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (first, second), m = await _hover(["match"], calls=("elem_2", "elem_2"))
    _shipped(first)
    assert second.error is None
    m.verify.assert_awaited_once()
    assert (
        "re-query returned the accepted locator (signal: element-verifier-not-asked)" in caplog.text
    )
    assert "point-only-refused" not in caplog.text


async def test_point_only_requery_refusal_keeps_the_validated_locator(caplog):
    """Ruling 5: a point-only refusal on a re-query takes the requery-kept return."""
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (first, second), m = await _hover(
            ["match", "unsure"],
            calls=("elem_2", "elem_2"),
            engines=[FOUND, {**FOUND, "best_locator": "css=#other"}],
        )
    _shipped(first)
    assert second.error is None and "Locator: css=#pick" in second.extracted_content
    assert "(signal: element-verifier-requery-kept)" in caplog.text
    assert "(signal: element-verifier-point-only-refused)" in caplog.text


CONFIRMED = ("could not be confirmed", "that could not be confirmed")
JUDGED = ("judged the new pick a different element", "the verifier judged different")


@pytest.mark.parametrize(
    ("spec", "second", "extra", "wording"),
    [
        (HOVER, ["unsure"], None, CONFIRMED),
        (CLICK, [SILENT, SILENT], {"expected_text": "Checkout"}, CONFIRMED),
        (CLICK, [("mismatch", REASON)], None, JUDGED),
    ],
    ids=["point-only-unsure", "silence-refused", "mismatch"],
)
async def test_requery_refusal_says_why_the_validated_locator_stands(
    spec, second, extra, wording, caplog
):
    """R12: only a "mismatch" says the verifier judged the new pick different."""
    eid = spec["id"]
    other = CONFIRMED if wording is JUDGED else JUDGED
    with (
        caplog.at_level(logging.INFO, logger=LOGGER),
        patch.object(config.locator, "enable_action_fit", True),
        patch(COUNT, new=AsyncMock(return_value=0)),
    ):
        (first, second_result), m = await _run(
            [eid, eid],
            ["match", *second],
            elements=(spec,),
            engines=[FOUND, {**FOUND, "best_locator": "css=#other"}],
            extra=extra,
        )
    _shipped(first)
    assert second_result.error is None
    assert "Locator: css=#pick" in second_result.extracted_content
    assert wording[0] in second_result.extracted_content
    assert other[0] not in second_result.extracted_content
    line = next(msg for msg in caplog.messages if "signal: element-verifier-requery-kept" in msg)
    assert wording[1] in line and other[1] not in line


# ---- ruling 1: one definition, used by the pass-through and by registration ------------------


def test_point_only_predicate():
    po = pointed_identity.point_only
    assert po(None, None, True, "get_text", None)
    assert po({}, "  ", True, "get_text", False)
    assert not po({"tagName": "a"}, None, True, "get_text", None)  # element data
    assert not po(None, "Me", True, "get_text", None)  # words
    assert not po(None, None, False, "get_text", None)  # not locate-only
    assert not po(None, None, True, None, None)  # flag off
    assert not po(None, None, True, "get_text", True)  # a collection
    assert not po(None, None, True, "click", None)  # the identity gate proves it


async def test_the_no_evidence_pass_through_asks_the_predicate(page, cascade):
    target = AsyncMock(return_value=object())
    with (
        patch("browser_service.agent.actions.pointed_target", new=target),
        patch("browser_service.agent.actions.point_only", return_value=False) as po,
    ):
        result = await _call(page, action="get_text", locate_only=True)
    po.assert_called_once_with(None, None, True, "get_text", None)
    assert result["error_type"] == "NoElementEvidence"
    cascade.assert_not_called()


async def test_registration_asks_the_predicate_with_the_engines_inputs(caplog):
    with (
        caplog.at_level(logging.INFO, logger=LOGGER),
        patch("browser_service.agent.registration.point_only", return_value=True) as po,
        patch.object(config.locator, "enable_action_fit", True),
    ):
        (first,), m = await _run(["elem_1"], ["unsure"], extra={"expected_text": "Sign in"})
    # an empty is_collection means one element: the engine and the predicate get False
    po.assert_called_once_with(None, "Sign in", False, "click", False)
    _refused(first)
    assert "(signal: element-verifier-point-only-refused)" in caplog.text


# ---- a wordless read of one empty display (empty_named_read) ships only on "match" -----------

SCREEN = {"id": "elem_6", "action": "get_text", "value": "", "description": "calculator display"}
EMPTY_NAMED = {**FOUND, "empty_named_read": True}


async def _screen(verdicts=(), calls=("elem_6",), engine=EMPTY_NAMED, **kw):
    """A read with no element data and no words, shipped from its candidate (actions.py flags it)."""
    with patch.object(config.locator, "enable_action_fit", True):
        return await _run(
            list(calls), verdicts, elements=(SCREEN,), engines=[engine] * len(calls), **kw
        )


async def test_empty_named_read_match_ships_and_the_verifier_is_told_its_own_facts(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (result,), m = await _screen(["match"])
    _shipped(result)
    m.read.assert_awaited_once_with("locator(css=#pick)", own=True, around="")
    m.verify.assert_awaited_once_with(LLM, QUERY, SCREEN["description"], "get_text", FACTS)
    assert "point-only-refused" not in caplog.text


@pytest.mark.parametrize(
    ("verdicts", "kw", "asks"),
    [
        ([("mismatch", REASON)], {}, 1),
        (["unsure"], {}, 1),
        ([SILENT, SILENT], {}, 2),
        ([("skipped", "no facts")], {"read_facts": AsyncMock(return_value=None)}, 1),
        ([], {"verifier_llm": None}, 0),
    ],
    ids=["mismatch", "unsure", "silent-twice", "facts-unavailable", "verifier-off"],
)
async def test_empty_named_read_without_a_match_is_refused(verdicts, kw, asks, caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (first, second), m = await _screen(verdicts * 2, calls=("elem_6", "elem_6"), **kw)
    _refused(first)
    assert "NOT FOUND" in second.extracted_content
    assert second.error is None
    assert m.verify.await_count == 2 * asks
    m.interaction.assert_not_awaited()
    assert "(signal: element-verifier-point-only-refused)" in caplog.text
    assert ("(signal: element-verifier-silent-reask)" in caplog.text) is (asks == 2)


async def test_a_read_without_the_flag_keeps_todays_rule(caplog):
    """No flag: own=False, and an "unsure" read ships as before."""
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (result,), m = await _screen(["unsure"], engine=FOUND)
    _shipped(result)
    m.read.assert_awaited_once_with("locator(css=#pick)", own=False, around="")
    assert "point-only-refused" not in caplog.text


# ---- bs #114 Fix 3: a judged locator ships again only on an answer ("match" / "unsure") ----------
# After the verifier called css=#pick a mismatch for this element, no non-answer ships css=#pick:
# silence, no facts, an error in the check, or the verifier not asked. Not counted (owner). On a new
# locator each of them keeps today's behaviour.

BOOM = RuntimeError("boom")


def _with(extra):
    """A ``_run`` hook: the last call adds ``extra`` to its parameters."""

    async def last(agent, params):
        return await agent.tools.registry.execute_action(
            "find_unique_locator", {**params, **extra}, browser_session=FakeBrowserSession()
        )

    return last


NON_ANSWERS = {
    # element, the second call's verdicts, its facts reader, its engine, its extra params, asks in all
    "silent-click": (CLICK, [SILENT, SILENT], None, {}, None, 3),
    "silent-read": (READ_1, [SILENT, SILENT], None, {}, None, 3),
    "silent-select": (SELECT, [SILENT, SILENT], None, {}, None, 3),
    "no-facts": (CLICK, [("skipped", "no facts")], [FACTS, None], {}, None, 2),
    "exception": (CLICK, [], [FACTS, BOOM], {}, None, 1),
    "not-asked-is-collection": (
        CLICK,
        [],
        None,
        {},
        {"is_collection": True, "row_anchor_text": "Sign in"},
        1,
    ),
    "not-asked-file-upload": (CLICK, [], None, {"element_type": "file-upload"}, None, 1),
}


async def _judged_then(kind, locator):
    element, second, facts, engine, extra, _ = NON_ANSWERS[kind]
    read = AsyncMock(side_effect=facts) if facts else None
    with (
        patch(COUNT, new=AsyncMock(return_value=0)),
        patch.object(config.locator, "enable_action_fit", True),
    ):
        return await _run(
            [element["id"]] * 2,
            [("mismatch", REASON), *second],
            elements=(element,),
            engines=[FOUND, {**FOUND, **engine, "best_locator": locator}],
            read_facts=read,
            extra=WORDS,
            last=_with(extra) if extra else None,
        )


@pytest.mark.parametrize("kind", list(NON_ANSWERS))
async def test_a_non_answer_never_ships_a_locator_judged_mismatch(kind, caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (first, second), m = await _judged_then(kind, "css=#pick")
    _refused(first)
    _retried_without_error(second)  # uncounted: a counted second refusal is NOT FOUND
    assert "NOT FOUND" not in second.extracted_content
    m.interaction.assert_not_awaited()
    assert m.verify.await_count == NON_ANSWERS[kind][-1]  # a silent read / select is asked twice
    line = next(msg for msg in caplog.messages if AFTER_MISMATCH in msg)
    assert "elem_1" in line and "'css=#pick'" in line and "gave no answer" in line
    assert "silent-words-agree" not in caplog.text and "ships as today" not in caplog.text


@pytest.mark.parametrize("kind", list(NON_ANSWERS))
async def test_a_non_answer_on_a_new_locator_keeps_todays_rule(kind, caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (first, second), m = await _judged_then(kind, "css=#other")
    _refused(first)
    _shipped(second, "css=#other")
    m.interaction.assert_awaited_once()
    assert AFTER_MISMATCH not in caplog.text


@pytest.mark.parametrize(
    ("element", "second"),
    [
        (CLICK, ["match"]),
        (READ_1, [SILENT, "match"]),
        (CLICK, ["unsure"]),
        (CLICK, [SILENT, "unsure"]),
    ],
    ids=["match", "read-silent-once-then-match", "unsure", "silent-once-then-unsure"],
)
async def test_an_answer_ships_a_locator_judged_mismatch(element, second, caplog):
    """ "unsure" is an answer, the facts cannot tell (owner, 17 Dec): it ships as today."""
    with (
        caplog.at_level(logging.INFO, logger=LOGGER),
        patch.object(config.locator, "enable_action_fit", True),
    ):
        (first, shipped), m = await _run(
            [element["id"]] * 2, [("mismatch", REASON), *second], elements=(element,)
        )
    _refused(first)
    _shipped(shipped)
    assert m.verify.await_count == 1 + len(second)
    assert AFTER_MISMATCH not in caplog.text


async def test_a_judged_locator_accepted_later_ships_when_it_is_queried_again(caplog):
    """A retry of the accepted locator (its click failed, say) is never refused."""
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (first, accepted, again), m = await _run(["elem_1"] * 3, [("mismatch", REASON), "match"])
    _refused(first)
    _shipped(accepted)
    _shipped(again)
    assert m.verify.await_count == 2
    assert AFTER_MISMATCH not in caplog.text


async def test_silence_on_a_judged_locator_keeps_the_accepted_one(caplog):
    agent = FakeAgent()
    with caplog.at_level(logging.INFO, logger=LOGGER), patch(COUNT, new=AsyncMock(return_value=0)):
        (first, accepted, kept), m = await _run(
            ["elem_1"] * 3,
            [("mismatch", REASON), "match", SILENT, SILENT],
            engines=[FOUND, OTHER, FOUND],
            extra=WORDS,
            agent=agent,
        )
    _refused(first)
    _shipped(accepted, "css=#other")
    assert kept.error is None and "Locator: css=#other" in kept.extracted_content
    assert "could not be confirmed" in kept.extracted_content
    assert _stops_queue(agent) is True
    assert (
        AFTER_MISMATCH in caplog.text and "(signal: element-verifier-requery-kept)" in caplog.text
    )


async def test_a_hidden_input_pick_is_remembered_by_its_input_locator(caplog):
    info = {"hidden_input": True, "input_locator": "input#agree"}
    proxy = {**FOUND, "best_locator": "css=label.proxy", "element_info": info}
    with caplog.at_level(logging.INFO, logger=LOGGER):
        (first, second), m = await _run(
            ["elem_1"] * 2,
            [("mismatch", REASON)],
            engines=[proxy, proxy],
            last=_with({"is_collection": True}),
        )
    _refused(first)
    _retried_without_error(second)
    assert "'input#agree'" in next(msg for msg in caplog.messages if AFTER_MISMATCH in msg)


# Every result that does not ship a pick stops the queued actions; ``_run`` checks the flag after each call.


async def test_an_identity_not_found_stops_the_queued_actions():
    agent = FakeAgent()
    unproven = {
        "found": False,
        "identity_unproven": "the locator missed the pointed element",
        "error": "The locator missed the pointed element.",
    }
    (first, second), _ = await _run(["elem_1"] * 2, engines=[unproven, unproven], agent=agent)
    assert first.error is not None
    assert "NOT FOUND" in second.extracted_content and second.error is None
    assert _stops_queue(agent) is True


async def test_an_absent_option_not_found_stops_the_queued_actions():
    agent = FakeAgent()
    absent = {**FOUND, "record_tier": True, "error": "the option Blue is not in the list"}
    (result,), m = await _run(
        ["elem_1"], ["match"], elements=(SELECT,), engines=[absent], agent=agent
    )
    m.interaction.assert_awaited_once()
    assert "NOT FOUND" in result.extracted_content and result.error is None
    assert _stops_queue(agent) is True


async def test_a_lower_confidence_repeat_stops_the_queued_actions():
    agent = FakeAgent()
    weak = {**FOUND, "semantic_match": False}
    (first, second), _ = await _run(["elem_1"] * 2, ["match"], engines=[FOUND, weak], agent=agent)
    _shipped(first)
    assert (
        second.error is None and "lower-confidence result was discarded" in second.extracted_content
    )
    assert _stops_queue(agent) is True

"""The third failed call closes an element, whatever the three reasons were (plan 2026-12-23, E1).

- Failed = a call that shipped nothing, the refusals of the identity gate, of the read gate, of bs #72 and
  of the element verifier included. The second refusal of one of those rules still answers NOT FOUND; it
  does not close the element (two passing runs found it on a later call).
- Not failed: a call lost to a dead browser or an error, and bs #114's silent verifier (owner: not
  counted). Our own timeout is not one of the agent's three; three timeouts close the element too.
- A closed element answers every later call with one line and no search. When nothing is open the run ends.
- An option the list does not hold is final already (record tier): it closes the element at once.
- The memory line says what is done, what is closed and which element is next.

The finder, the verifier and the step's action are faked; the last test moves a real page.
"""

import logging

import pytest

from tests.test_agent.page_service import Service, found, open_page
from tests.test_agent.test_element_verifier_wiring import FOUND, LOGGER, REASON, _run, _shipped
from tests.test_agent.test_failed_call_replies import IDENTITY, MISS, NO_EVIDENCE
from tests.test_agent.test_read_address_retry import UNCONFIRMED

A, B, C = "elem_1", "elem_2", "elem_3"
TIMEOUT = {**MISS, "error": "Smart locator finder timed out", "error_type": "TimeoutError"}
# reason → (what the finder answers, the verifier's verdict when it is asked)
REASONS = {
    "miss": (MISS, None),
    "identity": (IDENTITY, None),
    "read-address": (UNCONFIRMED, None),
    "no-evidence": (NO_EVIDENCE, None),
    "mismatch": (FOUND, ("mismatch", REASON)),
    "found": (FOUND, "match"),
    "timeout": (TIMEOUT, None),
}
CLOSED = (
    "'{}' was not found after 3 tries. Do not try it again: continue with the remaining elements."
)


def _reads(*ids):
    return [{"id": eid, "action": "get_text", "description": "a line"} for eid in ids]


async def _calls(steps, elements=None):
    """One call per (element id, reason), then further calls the finder must not see (reason None)."""
    asked = [(eid, REASONS[why]) for eid, why in steps if why]
    results, mocks = await _run(
        [eid for eid, _ in steps],
        [verdict for _, (_, verdict) in asked if verdict],
        engines=[engine for _, (engine, _) in asked] + [None] * (len(steps) - len(asked)),
        elements=elements or _reads(A, B, C),
    )
    assert mocks.engine.await_count == len(asked)
    return results


def _is_closed(result, element_id=A, then=" Next: elem_2.", done=False):
    assert result.extracted_content == CLOSED.format(element_id) + then
    assert result.error is None  # browser-use ends a run after 5 error results in a row
    assert result.long_term_memory is None  # it would hide the line above
    assert bool(result.is_done) is done
    return True


@pytest.mark.parametrize(
    "reasons",
    [
        ("miss", "miss", "miss"),
        ("mismatch", "mismatch", "mismatch"),
        ("identity", "identity", "identity"),
        ("read-address", "read-address", "read-address"),
        ("no-evidence", "no-evidence", "no-evidence"),
        ("miss", "identity", "mismatch"),
        ("mismatch", "miss", "read-address"),
        ("identity", "mismatch", "no-evidence"),
        ("no-evidence", "read-address", "miss"),
        ("miss", "miss", "identity"),
        ("miss", "miss", "mismatch"),
    ],
    ids="-".join,
)
async def test_the_third_failure_closes_whatever_the_reasons(reasons, caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        first, second, third, *later = await _calls(
            [(A, why) for why in reasons] + [(A, None), (A, None)]
        )
    for reply in (first, second):
        assert "was not found after" not in reply.extracted_content
    assert _is_closed(third)
    assert third.metadata["found"] is False
    assert third.metadata["error"] == (
        REASON if reasons[-1] == "mismatch" else REASONS[reasons[-1]][0]["error"]
    )
    for reply in later:  # the same line, and nothing that replaces the reason above
        assert _is_closed(reply)
        assert reply.metadata is None
    assert caplog.text.count("(signal: given-up)") == 1
    assert caplog.text.count("(signal: closed-element-not-searched)") == 2


@pytest.mark.parametrize("why", ["mismatch", "identity", "read-address", "no-evidence"])
async def test_a_second_refusal_is_still_not_found_and_the_third_call_is_searched(why):
    _, second, third = await _calls([(A, why), (A, why), (A, "found")])
    assert "recorded as NOT FOUND" in second.extracted_content and second.error is None
    _shipped(third)


async def test_an_element_found_on_the_third_call_starts_again():
    *_, third, fourth, fifth = await _calls(
        [(A, "mismatch"), (A, "identity"), (A, "found"), (A, "miss"), (A, "miss")]
    )
    _shipped(third)
    assert fourth.error and fifth.error  # the count began again


async def test_two_elements_in_turn_keep_their_own_counts():
    replies = await _calls(
        [(A, "miss"), (B, "mismatch"), (A, "mismatch"), (B, "miss"), (A, "identity"), (B, "miss")]
    )
    assert _is_closed(replies[4])
    assert _is_closed(replies[5], B, " Next: elem_3.")


@pytest.mark.parametrize("why", ["miss", "mismatch", "identity", "no-evidence"])
async def test_the_run_ends_when_the_last_open_element_closes(why):
    *_, last = await _calls([(A, "found"), (B, "miss"), (B, "miss"), (B, why)], _reads(A, B))
    assert _is_closed(last, B, then="", done=True)


async def test_a_wrong_pick_of_a_step_that_acts_is_not_done_by_hand():
    click = [{"id": A, "action": "click", "description": "the Pay button"}, *_reads(B)]
    *_, refused = await _calls([(A, "miss"), (A, "miss"), (A, "mismatch")], click)
    *_, missed = await _calls([(A, "miss")] * 3, click)
    by_hand = " Do not perform this step's action yourself."
    assert refused.extracted_content == CLOSED.format(A) + by_hand + " Next: elem_2."
    assert _is_closed(missed)  # the elements behind it may still need the click


# --- what does not count -------------------------------------------------------------------------


async def test_our_own_timeout_is_not_one_of_the_agents_three():
    replies = await _calls(
        [(A, "miss"), (A, "timeout"), (A, "miss"), (A, "timeout"), (A, "miss"), (A, None)]
    )
    assert [bool(r.error) for r in replies] == [True] * 4 + [False] * 2
    assert "not found after 5 tries" in replies[4].extracted_content
    assert replies[5].extracted_content == replies[4].extracted_content


async def test_a_page_that_always_times_out_does_not_hold_the_run():
    *_, third = await _calls([(A, "timeout")] * 3)
    assert _is_closed(third)


async def test_a_call_that_raised_does_not_count():
    results, _ = await _run(
        [A] * 5,
        engines=[MISS, MISS, RuntimeError("boom"), RuntimeError("boom"), MISS],
        elements=_reads(A, B),
    )
    assert "boom" in results[2].error and "boom" in results[3].error
    assert "after 3 tries" in results[4].extracted_content


# --- what the agent is told is done, closed and next ----------------------------------------------


async def test_the_memory_line_names_done_closed_and_next():
    replies = await _calls(
        [(A, "found"), (B, "miss"), (B, "miss"), (B, "miss"), (C, "found"), (A, "found")],
        _reads(A, B, C, "elem_4"),
    )
    assert replies[0].long_term_memory == "elem_1 validated = css=#pick · DONE · next: elem_2"
    assert _is_closed(replies[3], B, " Next: elem_3.")
    tail = " · DONE · closed: elem_2 · next: elem_4"
    assert replies[4].long_term_memory == "elem_3 validated = css=#pick" + tail
    assert replies[5].long_term_memory == "elem_1 validated = css=#pick" + tail  # asked again


async def test_an_element_reported_not_found_is_next_only_when_nothing_else_is_open():
    replies = await _calls(
        [(A, "mismatch"), (A, "mismatch"), (B, "found"), (C, "found"), (A, "miss")]
    )
    assert replies[2].long_term_memory.endswith(" · DONE · next: elem_3")
    assert replies[3].long_term_memory.endswith(" · DONE · next: elem_1, one last try")
    assert _is_closed(replies[4], then="", done=True)


async def test_the_last_element_names_nothing():
    (only,) = await _calls([(A, "found")], _reads(A))
    assert only.long_term_memory == "elem_1 validated = css=#pick"
    assert only.is_done is True


async def test_a_located_only_step_is_never_called_done():
    """One flag stands for a hover or an upload (nobody performed it) and for a wait or a count (complete
    once found): the line is true for each of them and still names what comes next."""
    located = [{**step, "locate_only": True} for step in _reads(A, B)]
    replies = await _calls(
        [(A, "found"), (A, "found"), (B, "miss"), (B, "miss"), (B, "miss"), (A, "found")],
        [*located, *_reads(C)],
    )
    line = "elem_1 validated = css=#pick · locator stored, no action performed"
    assert replies[0].long_term_memory == f"{line} · next: elem_2"
    assert replies[1].long_term_memory == f"{line} · next: elem_2"  # asked again
    assert replies[5].long_term_memory == f"{line} · closed: elem_2 · next: elem_3"
    (only,) = await _calls([(A, "found")], located[:1])
    assert only.long_term_memory == "elem_1 validated = css=#pick" and only.is_done is True


async def test_an_action_that_failed_is_not_called_done():
    """The step is still open work: nothing else is named beside it, on a weak re-query too."""

    async def failed(*_args, **_kw):
        return "not clicked", "auto_failed", "click", ""

    click = [{"id": A, "action": "click", "description": "the Pay button"}, *_reads(B)]
    weak = {**FOUND, "best_locator": "role=dialog", "semantic_match": False}
    (first, again), _ = await _run(
        [A, A], ["match"], engines=[FOUND, weak], elements=click, interaction=failed
    )
    assert first.long_term_memory == "elem_1 ⚠️ click NOT performed · validated = css=#pick"
    assert again.long_term_memory == "elem_1 validated = css=#pick"


# --- the record tier's final refusal ---------------------------------------------------------------


async def _option_missing(*_args, record_out=None, **_kw):
    record_out["outcome"] = "option_missing"
    return "the option is not there", "auto_failed", "select", "Atlantis"


@pytest.mark.parametrize("last", [False, True], ids=["others-open", "last-element"])
async def test_an_option_the_list_does_not_hold_closes_at_once(last):
    select = [{"id": A, "action": "select", "value": "Atlantis", "description": "the country"}]
    results, mocks = await _run(
        [A, A],
        ["match"],
        engines=[FOUND, None],
        elements=select if last else [*select, *_reads(B)],
        interaction=_option_missing,
    )
    assert mocks.engine.await_count == 1
    line = (
        "'elem_1': option not shown in the list the click opened; it is recorded as NOT FOUND. Do not "
        "retry it or select it yourself — move to the next element."
    )
    for reply in results:
        assert reply.extracted_content == line + ("" if last else " Next: elem_2.")
        assert bool(reply.is_done) is last and reply.error is None
    assert results[0].metadata["record_tier"] == "option_missing"


# --- on a real page --------------------------------------------------------------------------------


@pytest.mark.integration
async def test_a_navigation_in_between_does_not_start_the_count_again():
    """As before E1: only a found element starts its count again."""
    async with open_page("<h1>One</h1><button>Pay</button>") as page:
        service = Service(page, _reads(A, B))
        assert not found(await service.call((900, 900), expected_text="Nowhere at all"))
        assert not found(await service.call((900, 900), expected_text="Nowhere at all"))
        await page.set_content("<h1>Two</h1><button>Pay</button>")
        third = await service.call((900, 900), expected_text="Nowhere at all")
        assert _is_closed(third)
        later = await service.call("h1", expected_text="Two")  # there now, and closed
        assert _is_closed(later)

"""What the agent is told when find_unique_locator found nothing, and when an element is given up.

- An indexed miss says what the number stands for, whole: browser-use cuts an ``error`` to its first and
  last 100 characters, so the text also goes out as ``extracted_content``. No secret or password value is in it.
- An index-less miss asks for the element's OWN [number], or its centre and exact text when it shows none.
- The third failed call for one element closes it with no ``error``: browser-use ends a run after 5 error
  results in a row, and the elements after it were never tried (22 Dec 2026, d02: 2 of 6 elements).
  Every refusal counts, whatever its cause (23 Dec 2026, E1: test_element_closes.py); the identity and
  no-evidence rules of two still answer their second refusal.

The engine is faked; the last class runs browser-use's real Agent on a fake HTTP transport.
"""

import json
import logging
from unittest.mock import AsyncMock, PropertyMock, patch

import pytest
from browser_use.browser.session import BrowserSession

from browser_service.agent.registration import register_custom_actions
from tests.test_agent.test_indexed_read_screen_point import FakeBrowserSession as MappedSession
from tests.test_agent.test_indexed_read_screen_point import FakeNode
from tests.test_agent.test_no_evidence_retry_cap import _final as _no_evidence_final
from tests.test_agent.test_no_evidence_retry_cap import _refusal
from tests.test_agent.test_vision_escalation import FakeAgent, _fake_playwright
from tests.test_openrouter_provider import _run_real_agent, _Wire
from tests.test_tasks.test_workflow_execution import (  # workflow_harness is a fixture
    FakeActionResult,
    FakeStep,
    arm,
    run_workflow,
    workflow_harness,
)

A, B, C = "elem_1", "elem_2", "elem_3"
LOGGER = "browser_service.agent.registration"
SECRET = "Zq131-made-up-7"
MISS = {"found": False, "error": "Could not find unique locator", "error_type": "NoLocator"}
WHY = "finds <a> at (1, 2); the element you pointed at is <b> at (3, 4)"
IDENTITY = {"found": False, "error": f"Your locator {WHY}.", "identity_unproven": WHY}
NO_EVIDENCE = _refusal(A)
FOUND = {"found": True, "best_locator": "id=ok", "validated": True}


def _node(text="", tag="TD", **attributes):
    node = FakeNode(x=10, y=10, width=100, height=20)
    node.node_name = tag
    node.attributes = {name.replace("_", "-"): value for name, value in attributes.items()}
    node.get_all_children_text = lambda: text
    return node


def _specs(*ids, action="get_text"):
    return [{"id": eid, "action": action, "value": ""} for eid in ids]


async def _run(calls, elements=None, nodes=None, secrets=None):
    """One find_unique_locator per (element id, engine result, element index) in ``calls``."""
    agent = FakeAgent()
    engine = AsyncMock(side_effect=[{**result, "element_id": eid} for eid, result, _ in calls])
    results = []
    with (
        patch("browser_service.agent.actions.find_unique_locator_action", new=engine),
        patch("playwright.async_api.async_playwright", new=_fake_playwright()),
    ):
        assert register_custom_actions(agent, elements=elements or _specs(A, B, C), secrets=secrets)
        for eid, _, index in calls:
            params = {"x": 500, "y": 300, "element_id": eid, "element_description": "the month"}
            if index is not None:
                params["element_index"] = index
            result = await agent.tools.registry.execute_action(
                "find_unique_locator", params, browser_session=MappedSession(nodes or {})
            )
            # bs #114: whatever was queued after a call that shipped nothing does not run
            stops = agent.tools.registry.registry.actions["find_unique_locator"].terminates_sequence
            assert stops is ("LOCATOR VALIDATED" not in (result.extracted_content or ""))
            results.append(result)
    return results


def _given_up(element_id, then=B):
    return (
        f"'{element_id}' was not found after 3 tries. Do not try it again: continue with "
        f"the remaining elements." + (f" Next: {then}." if then else "")
    )


def _is_given_up(result, element_id=A, then=B, done=False):
    assert result.error is None
    assert result.extracted_content == _given_up(element_id, then)
    assert result.long_term_memory is None  # browser-use would drop the text above
    assert bool(result.is_done) is done
    assert result.metadata["found"] is False
    assert not result.metadata.get("include_screenshot")
    return True


class TestTheReplyToAMiss:
    async def test_an_indexed_miss_says_what_the_number_stands_for(self):
        (reply,) = await _run([(A, MISS, 59)], nodes={59: _node("Mo\n  Tu We")})

        assert reply.extracted_content == (
            "Element [59] is <td> showing 'Mo Tu We'. It gave no locator for 'elem_1': Could not "
            "find unique locator. If it is not the element you mean, leave element_index out: send "
            "the right element's centre on the screenshot and its exact visible text."
        )
        assert reply.error.startswith("FAILED: Could not find unique locator for elem_1.")
        # the description is copied word for word: it is never the thing to change
        assert "description" not in reply.error
        assert reply.long_term_memory is None
        assert reply.metadata["include_screenshot"] is True

    async def test_the_text_is_cut_at_40_characters(self):
        (reply,) = await _run([(A, MISS, 5)], nodes={5: _node("x" * 41)})
        assert f"showing '{'x' * 40}'." in reply.extracted_content

    async def test_a_number_that_is_not_on_the_page_says_so(self):
        """The rest is the index-less reply: such a number counts as not given (E2, 2026-12-23)."""
        stale, zero = [
            (await _run([(A, MISS, index)], nodes={59: _node("Mo")}))[0] for index in (42, 0)
        ]
        less = "No locator for 'elem_1': Could not find unique locator. "
        assert stale.extracted_content.startswith(
            f"Element [42] is not in the DOM list now. {less}"
        )
        assert zero.extracted_content.startswith(less)  # a filled-in number is not worth a word

    @pytest.mark.parametrize(
        "node, said",
        [
            (_node(tag="svg"), "Element [5] is <svg>. It gave"),
            (_node(tag="INPUT", type="password", value=SECRET), "Element [5] is <input>. It gave"),
            (
                _node(SECRET, tag="DIV", nlrf_secret="", aria_label="API key"),
                "Element [5] is <div> showing 'API key'. It gave",
            ),
            # the mark hides a field and what is inside it, never the container around it
            (_node(f"Key: {SECRET}", tag="FORM"), "Element [5] is <form>. It gave"),
        ],
        ids=["no-text", "password", "secret-field", "around-a-secret-field"],
    )
    async def test_a_text_that_cannot_be_shown_is_left_out(self, node, said):
        (reply,) = await _run([(A, MISS, 5)], nodes={5: node}, secrets={"KEY": SECRET})
        assert reply.extracted_content.startswith(said)
        assert SECRET not in reply.extracted_content + reply.error

    @pytest.mark.parametrize("index", [5, None], ids=["indexed", "index-less"])
    async def test_a_reason_that_quotes_a_secret_is_left_out(self, index, caplog):
        caplog.set_level(logging.DEBUG)
        quoting = {**MISS, "error": f'resolved to 2 elements: <input value="{SECRET}">'}
        (reply,) = await _run(
            [(A, quoting, index)], nodes={5: _node("Key")}, secrets={"KEY": SECRET}
        )
        assert "Could not find unique locator" in reply.extracted_content
        assert SECRET not in reply.extracted_content + reply.error + caplog.text

    async def test_an_index_less_miss_never_demands_a_number(self):
        (reply,) = await _run([(A, MISS, None)])

        assert reply.extracted_content == reply.error
        assert reply.error == (
            "No locator for 'elem_1': Could not find unique locator. "
            "A screenshot of the current page is attached to your next message (when available) — "
            "re-examine it together with the DOM state and find the element described as 'the "
            "month'. If the element itself shows a [number], send it as element_index. If not, "
            "send its centre on the screenshot as x, y and its exact visible text as "
            "expected_text. Never use another element's number."
        )


class TestTheThirdFailedCall:
    @pytest.mark.parametrize(
        "indices",
        [(7, 7, 7), (None, None, None), (7, 7, None), (7, None, 7)],
        ids=["indexed", "index-less", "then-index-less", "mixed"],
    )
    async def test_it_gives_the_element_up(self, indices, caplog):
        with caplog.at_level(logging.INFO, logger=LOGGER):
            first, second, third = await _run([(A, MISS, i) for i in indices])

        for reply in (first, second):
            assert reply.error
            assert reply.metadata["include_screenshot"] is True
        assert _is_given_up(third)
        assert third.metadata["error"] == MISS["error"]  # the engine's reason, not "3 tries"
        assert [m for m in caplog.messages if "(signal: given-up)" in m] == [
            "⛔ GIVEN UP: elem_1 after 3 failed calls (signal: given-up)"
        ]

    async def test_a_further_call_is_answered_with_the_same_line(self):
        *_, third, fourth = await _run([(A, MISS, 7)] * 4)
        assert _is_given_up(third)
        assert fourth.extracted_content == third.extracted_content
        assert fourth.error is None and fourth.metadata is None  # nothing was searched

    async def test_a_find_after_two_failures_ships_and_starts_the_count_again(self):
        _, _, found, again, twice = await _run(
            [(A, MISS, 7), (A, MISS, None), (A, FOUND, 7), (A, MISS, 7), (A, MISS, 7)]
        )
        assert found.error is None
        assert found.metadata["best_locator"] == "id=ok"
        assert again.error and twice.error

    async def test_a_validated_element_is_not_called_not_found(self):
        """Its failed re-queries end too, and the locator it has stands."""
        *_, third = await _run([(A, FOUND, 7)] + [(A, MISS, 7)] * 3)
        assert third.error is None
        assert third.extracted_content == (
            "'elem_1' was not found after 3 tries; its earlier validated locator stands. Do not "
            "try it again: continue with the remaining elements. Next: elem_2."
        )

    async def test_two_elements_failing_in_turn_keep_their_own_counts(self):
        replies = await _run([(eid, MISS, 7) for eid in (A, B, A, B, A, B)])
        assert [bool(r.error) for r in replies] == [True, True, True, True, False, False]
        assert _is_given_up(replies[4], A)
        assert _is_given_up(replies[5], B, then=C)


class TestTheRunEndsByItself:
    async def test_on_the_last_open_element(self):
        *_, last = await _run([(A, FOUND, 7)] + [(B, MISS, 7)] * 3, _specs(A, B))
        assert _is_given_up(last, B, then="", done=True)

    async def test_on_a_find_after_a_given_up_element(self):
        *_, open_, last = await _run(
            [(A, MISS, 7)] * 3 + [(B, FOUND, 7), (C, FOUND, 7)], _specs(A, B, C)
        )
        assert open_.is_done is False
        assert last.is_done is True
        assert "All 3 elements done, not found: elem_1. " in last.extracted_content
        assert "locators found" not in last.extracted_content

    async def test_not_while_a_later_element_is_open(self):
        """A given-up click: the elements that depend on it are still tried."""
        elements = [*_specs(A, action="click"), *_specs(B)]
        *_, third = await _run([(A, MISS, 7)] * 3, elements)
        assert _is_given_up(third)

    async def test_when_every_element_is_given_up(self):
        *_, last = await _run([(A, MISS, 7)] * 3 + [(B, MISS, None)] * 3, _specs(A, B))
        assert _is_given_up(last, B, then="", done=True)

    async def test_all_found_says_what_it_said(self):
        *_, last = await _run([(A, FOUND, 7), (B, FOUND, 7)], _specs(A, B))
        assert last.is_done is True
        assert "All 2 locators found. " in last.extracted_content


class TestBesideTheRulesOfTwo:
    async def test_an_identity_refusal_counts_as_a_failed_call(self):
        first, second, third = await _run([(A, IDENTITY, 7), (A, MISS, 7), (A, MISS, None)])
        assert "Point at the element itself" in first.error
        assert second.error
        assert _is_given_up(third)

    async def test_the_identity_rule_keeps_its_own_two(self):
        first, second = await _run([(A, IDENTITY, 7), (A, IDENTITY, 7)])
        assert "Point at the element itself" in first.error
        assert second.error is None
        assert "was again not the element you pointed at" in second.extracted_content

    async def test_a_first_identity_refusal_can_be_the_third_failure(self):
        *_, third = await _run([(A, MISS, 7), (A, MISS, 7), (A, IDENTITY, 7)])
        assert _is_given_up(third)

    async def test_a_miss_after_the_identity_not_found_does_not_open_the_element_again(self):
        _, second, third = await _run([(A, IDENTITY, 7), (A, IDENTITY, 7), (A, MISS, 7)])
        assert "it is recorded as NOT FOUND" in second.extracted_content
        assert _is_given_up(third)

    async def test_the_no_evidence_rule_keeps_its_own_two(self):
        _, second = await _run([(A, NO_EVIDENCE, None)] * 2)
        assert second.error is None
        assert second.extracted_content == _no_evidence_final(A)

    async def test_a_first_no_evidence_refusal_can_be_the_third_failure(self):
        *_, third = await _run([(A, MISS, 7), (A, MISS, 7), (A, NO_EVIDENCE, None)])
        assert _is_given_up(third)
        assert third.metadata["evidence"] == "none"


class TestWhatIsReported:
    @pytest.mark.parametrize("third", [MISS, NO_EVIDENCE], ids=["checked", "nothing-checked"])
    def test_not_found_with_the_real_reason(self, workflow_harness, third):
        import asyncio

        replies = asyncio.run(
            _run([(A, MISS, 7), (A, MISS, 7), (A, third, None), (B, FOUND, 7)], _specs(A, B))
        )
        arm(workflow_harness, [FakeStep([FakeActionResult(r.metadata)]) for r in replies])
        run_workflow(workflow_harness, elements=[{"id": A}, {"id": B}])

        records = workflow_harness.updates[-1][1]["results"]["results"]
        given_up = next(r for r in records if r["element_id"] == A)
        assert given_up["found"] is False
        assert given_up["error"] == MISS["error"]
        assert given_up["error_type"] == "NoLocator"
        assert next(r for r in records if r["element_id"] == B)["found"] is True


class TestWithBrowserUsesOwnAgent:
    def test_three_lost_elements_do_not_end_the_run_early(self, workflow_harness):
        """Nine failed calls in a row, each with another call queued behind it: five error results never
        come together, the queued call never runs, and the agent reads the whole reply, not
        browser-use's first and last 100 characters."""
        wire = _Wire()
        failures, texts = [], []
        engine = AsyncMock(side_effect=lambda **call: {**MISS, "element_id": call["element_id"]})

        async def steps(agent):
            assert register_custom_actions(agent, elements=_specs(A, B, C))
            for eid in (A, A, A, B, B, B, C, C, C):
                call = {
                    "x": 500,
                    "y": 300,
                    "element_id": eid,
                    "element_description": "the month",
                    "element_index": 59,
                }
                wire.content = json.dumps({"action": [{"find_unique_locator": call}] * 2})
                await agent.step()
                failures.append(agent.state.consecutive_failures)
                texts.append(agent.state.last_result[-1].extracted_content)
            assert agent.state.last_result[-1].is_done is True

        with (
            patch("browser_service.agent.actions.find_unique_locator_action", new=engine),
            patch("playwright.async_api.async_playwright", new=_fake_playwright()),
            patch(
                "browser_service.browser.browser_use_link.cdp_url_of",
                return_value="ws://127.0.0.1:1/x",
            ),
            patch.object(BrowserSession, "cdp_client", new_callable=PropertyMock),
            patch.object(
                BrowserSession, "is_cdp_connected", new_callable=PropertyMock, return_value=True
            ),
        ):
            _run_real_agent(workflow_harness, "D", wire, steps)

        assert failures == [1, 2, 0] * 3
        assert engine.await_count == 9
        for text, body in zip(texts[:-1], wire.bodies[1:], strict=True):
            assert json.dumps(text)[1:-1] in json.dumps(body["messages"])

"""``then``: what the test does right after an element's own action is named to the agent (plan 2026-12-23, C1).

A key, a second click or a step back has no element of its own, so nobody did it and the next element was
searched on the wrong page (docs/TODO.md row 35 of NLRF: Enter was never pressed). bs performs none of it:
the reply and the memory line, the only text that survives a success, say what is still to do before they
name the next element. Our own tool still never repeats an action.

The first tests fake the finder and the action; the last ones drive a real page.
"""

import pytest

from browser_service.agent.registration import register_custom_actions
from tests.test_agent.page_service import Service, found, open_page, shipped
from tests.test_agent.test_element_closes import REASONS
from tests.test_agent.test_element_verifier_wiring import FOUND, _run

A, B, C = "elem_1", "elem_2", "elem_3"
TYPE = {"id": A, "action": "input", "value": "shoes", "description": "the search box"}
CLICK = {"id": A, "action": "click", "description": "the next month arrow"}
READS = [{"id": eid, "action": "get_text", "description": "a line"} for eid in (B, C)]
HOW = "by you (send_keys, click or go_back, not find_unique_locator)"
MONTH = 'click it again until the month label shows "September 2026"'


def _acting(status="auto_ok"):
    """``_do_interaction``'s contract: an action is performed once, then never again."""

    async def act(_session, _page, _loc, element_id, _index, specs, performed, **_kw):
        action = specs[element_id]["action"]
        if action == "get_text" or element_id in performed:
            return "", "not_applicable", action, ""
        if status == "auto_ok":
            performed.add(element_id)
        return "\nnote", status, action, ""

    return act


async def _calls(first, calls=(A,), status="auto_ok", engines=None):
    results, _ = await _run(
        list(calls),
        ["match"] * len(calls),
        engines=engines,
        elements=[first, *READS],
        interaction=_acting(status),
    )
    return results


@pytest.mark.parametrize(
    "spec, then, todo",
    [
        (TYPE, ["press Enter"], "press Enter"),
        (CLICK, ["click it again"], "click it again"),
        (CLICK, [MONTH], MONTH),
        (
            TYPE,
            ["press Tab", "press Enter", "go back"],
            "press Tab, then press Enter, then go back",
        ),
    ],
    ids=["key", "second-click", "until", "three"],
)
async def test_the_reply_and_the_memory_line_say_what_is_still_to_do(spec, then, todo):
    (result,) = await _calls({**spec, "then": then})
    assert result.extracted_content.endswith(
        f"Now {todo}: the test does it next. Then proceed to the next element."
    )
    assert result.long_term_memory == (
        f"elem_1 ✅ {spec['action']} performed · validated = css=#pick"
        f" · still to do, {HOW}: {todo} · next: elem_2"
    )


async def test_a_step_that_only_reads_is_not_called_done_either():
    """Read the title, then go back: the next element is on the page before."""
    (result,) = await _calls({**READS[0], "id": A, "then": ["go back"]})
    assert result.long_term_memory == (
        f"elem_1 validated = css=#pick · still to do, {HOW}: go back · next: elem_2"
    )


async def test_a_located_only_step_keeps_its_words():
    (result,) = await _calls({**READS[0], "id": A, "locate_only": True, "then": ["press Escape"]})
    assert result.long_term_memory == (
        "elem_1 validated = css=#pick · locator stored, no action performed"
        f" · still to do, {HOW}: press Escape · next: elem_2"
    )


async def test_an_action_that_failed_comes_first():
    (result,) = await _calls({**TYPE, "then": ["press Enter"]}, status="auto_failed")
    assert result.long_term_memory == (
        "elem_1 ⚠️ input NOT performed · validated = css=#pick"
        f" · once it is done, {HOW}: press Enter"
    )


@pytest.mark.parametrize("spec", [CLICK, {**READS[0], "id": A}], ids=["click", "read"])
@pytest.mark.parametrize("weak", [False, True], ids=["same", "weaker"])
async def test_an_element_asked_again_is_not_told_to_do_it_twice(spec, weak):
    """The agent may have pressed the key already: only it knows."""
    again = {**FOUND, "best_locator": "role=dialog", "semantic_match": False} if weak else FOUND
    _, second = await _calls({**spec, "then": ["go back"]}, (A, A), engines=[FOUND, again])
    assert second.long_term_memory.endswith(
        f" · if you did not do it yet, {HOW}: go back · next: elem_2"
    )


async def test_nothing_is_left_to_do_after_the_last_element():
    results, _ = await _run(
        [A], ["match"], elements=[{**TYPE, "then": ["press Enter"]}], interaction=_acting()
    )
    assert results[0].is_done is True  # no element follows: the page behind the key is not needed
    assert results[0].long_term_memory == "elem_1 ✅ input performed · validated = css=#pick"


@pytest.mark.parametrize("why", ["miss", "mismatch", "identity", "read-address", "no-evidence"])
@pytest.mark.parametrize("spec", [CLICK, {**READS[0], "id": A}], ids=["click", "read"])
async def test_nothing_is_to_do_after_an_element_that_was_not_found(spec, why):
    """ "go back" without the element would leave the page the next one is on. Asked again, NOT FOUND,
    closed, and asked once more when closed: none of these replies names the step, nor how to do it."""
    engine, verdict = REASONS[why]
    results, _ = await _run(
        [A] * 4 + [B],
        [verdict] * 3 + ["match"] if verdict else ["match"],
        engines=[engine] * 3 + [None, FOUND],
        elements=[{**spec, "then": ["go back"]}, *READS],
        interaction=_acting(),
    )
    *lost, following = results
    assert "was not found after 3 tries" in lost[3].extracted_content
    for reply in [*lost, following]:
        said = f"{reply.extracted_content}{reply.error}{reply.long_term_memory}"
        assert "go back" not in said and "go_back" not in said


@pytest.mark.parametrize("then", [None, [], "press Enter", ["type shoes"], [""], [7]], ids=repr)
async def test_without_a_known_step_every_word_stays_as_it_was(then):
    (plain,), (given,) = await _calls(TYPE), await _calls({**TYPE, "then": then})
    assert given.extracted_content == plain.extracted_content
    assert given.extracted_content.endswith("\nProceed to the next element.")
    assert given.long_term_memory == plain.long_term_memory
    assert plain.long_term_memory == (
        "elem_1 ✅ input performed · validated = css=#pick · DONE · next: elem_2"
    )


def test_the_tools_the_line_names_exist():
    from types import SimpleNamespace

    agent = SimpleNamespace(tools=None, settings=None)
    assert register_custom_actions(agent, elements=[TYPE])
    assert {"send_keys", "click", "go_back", "find_unique_locator"} <= set(
        agent.tools.registry.registry.actions
    )


# --- on a real page --------------------------------------------------------------------------------

SEARCH = """<style>*{margin:0} input,p,button{display:block;margin:20px;height:40px;width:300px}</style>
<input id="q" name="q" placeholder="Search"><p class="hint">Type a word</p>
<script>
  document.getElementById('q').addEventListener('keydown', e => {
    if (e.key === 'Enter')
      document.body.innerHTML = '<h1 class="results">Results for ' + e.target.value + '</h1>';
  });
</script>"""
COUNTER = """<style>*{margin:0} button,p{display:block;margin:20px;height:40px;width:300px}</style>
<button id="next" onclick="months.textContent = ++n">Next</button><p id="months">0</p>
<p class="year">2026</p><script>let n = 0; const months = document.getElementById('months');</script>"""


@pytest.mark.integration
@pytest.mark.fixture
async def test_the_next_element_is_searched_on_the_page_the_key_opened():
    elements = [{**TYPE, "then": ["press Enter"]}, {**READS[0], "description": "the results title"}]
    async with open_page(SEARCH) as page:
        service = Service(page, elements, index={3: "#q"})
        first = await service.call("#q", element_index=3, expected_text="Search")
        assert found(first) and "press Enter · next: elem_2" in first.long_term_memory
        assert await page.locator(".results").count() == 0  # bs pressed nothing
        await page.keyboard.press("Enter")  # the agent's send_keys: the field still has the focus
        service.index = {}  # the next page shows no control
        second = await service.call("h1", element_id=B, expected_text="Results for shoes")
        assert found(second) and second.is_done
        assert await page.locator(shipped(second)).inner_text() == "Results for shoes"


@pytest.mark.integration
@pytest.mark.fixture
@pytest.mark.parametrize("then", [["press Enter"], []], ids=["key", "no-key"])
async def test_a_field_keeps_the_focus_for_the_key_that_follows(then):
    """Before a second typing step bs leaves the field; the key would then go to the page."""
    second = {"id": B, "action": "input", "value": "12", "description": "the size box"}
    two = '<input id="q" placeholder="Search"><p>x</p><input id="size" placeholder="Size">'
    async with open_page(two) as page:
        service = Service(page, [{**TYPE, "then": then}, second], index={3: "#q", 4: "#size"})
        assert found(await service.call("#q", element_index=3, expected_text="Search"))
        assert await page.evaluate("document.activeElement.id") == ("q" if then else "")


@pytest.mark.integration
@pytest.mark.fixture
@pytest.mark.parametrize("then", [["click it again"], []], ids=["planned", "unplanned"])
async def test_our_own_tool_never_clicks_twice(then):
    """Planned or not, a second call for the element clicks nothing; the agent's own click is its own."""
    elements = [{**CLICK, "description": "the Next button", "then": then}, *READS]
    async with open_page(COUNTER) as page:
        service = Service(page, elements, index={3: "#next"})
        for _ in range(3):
            result = await service.call("#next", element_index=3, expected_text="Next")
            assert await page.locator("#months").inner_text() == "1"
        assert "already performed" in result.long_term_memory
        assert ("if you did not do it yet" in result.long_term_memory) is bool(then)
        await page.locator("#next").click()  # the agent's own click, as the line says
        assert await page.locator("#months").inner_text() == "2"

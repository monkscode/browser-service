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
from tests.test_agent.test_failed_call_replies import MISS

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
    assert {"send_keys", "click", "input", "go_back", "find_unique_locator"} <= set(
        agent.tools.registry.registry.actions
    )


# --- a step back to an element that is done (plan 2026-12-24) ----------------------------------------

BACK_HOW = (
    "by you (input, click, send_keys or go_back, with the [number] that element shows now, "
    "not find_unique_locator)"
)
BUTTON = {"id": B, "action": "click", "description": "the add button"}
LAST = {"id": C, "action": "get_text", "description": "the counter"}


async def _with_back(then, calls, engines=None, first=TYPE):
    """The plan's second element carries ``then``; one result per call."""
    results, _ = await _run(
        list(calls),
        ["match"] * sum(e is not MISS for e in engines or calls),
        engines=engines,
        elements=[first, {**BUTTON, "then": then}, LAST],
        interaction=_acting(),
    )
    return results


@pytest.mark.parametrize(
    "then",
    [
        ['type "bread" into elem_1 again', "press Enter"],
        ["click elem_1 again"],
        ["click elem_1 again", "click elem_2 again"],
    ],
    ids=["text", "click", "back-and-forth"],
)
async def test_a_step_back_names_the_tool_and_the_number(then):
    _, result = await _with_back(then, (A, B))
    todo = ", then ".join(then)
    assert f"Now {todo}: the test does it next." in result.extracted_content
    assert result.long_term_memory == (
        f"elem_2 ✅ click performed · validated = css=#pick · still to do, {BACK_HOW}: {todo}"
        " · next: elem_3"
    )


async def test_a_second_text_for_the_same_field():
    (result,) = await _calls({**TYPE, "then": ["press Enter", 'type "hats" into it']})
    assert result.long_term_memory.endswith(
        f'still to do, {BACK_HOW}: press Enter, then type "hats" into it · next: elem_2'
    )


@pytest.mark.parametrize("calls", [(A, A, A, B), (B,)], ids=["given-up", "never-asked"])
async def test_a_step_back_to_an_element_that_was_not_found_ends_the_line(calls):
    """Enter without the text would press the button a second time. The missing element is only read: one to act on
    would hold the button back (held_steps.py)."""
    then, read = (
        ["press Tab", 'type "bread" into elem_1 again', "press Enter"],
        {**TYPE, "action": "get_text"},
    )
    engines = [MISS] * (len(calls) - 1) + [FOUND]
    result = (await _with_back(then, calls, engines, first=read))[-1]
    assert f" · still to do, {HOW}: press Tab · " in result.long_term_memory
    assert "bread" not in str(result)
    result = (await _with_back(then[1:], calls, engines, first=read))[-1]
    assert result.extracted_content.endswith("\nProceed to the next element.")
    assert "still to do" not in result.long_term_memory and "bread" not in str(result)


async def test_our_tool_asked_for_the_step_back_answers_with_the_words():
    """It never acts twice, so "DONE, next" would lose the step for good. The element's own line is over."""
    first = {**TYPE, "then": ["press Enter"]}
    then = ['type "bread" into elem_1 again', "press Enter"]
    *_, asked = await _with_back(then, (A, B, A), first=first)
    assert asked.long_term_memory == (
        f"elem_1 ✅ already performed · validated = css=#pick · if you did not do it yet, {BACK_HOW}: "
        'type "bread" into elem_1 again, then press Enter · next: elem_3'
    )


async def test_an_element_that_no_line_goes_back_to_answers_as_before():
    *_, asked = await _with_back(["press Enter"], (A, B, A))
    assert asked.long_term_memory == (
        "elem_1 ✅ already performed · validated = css=#pick · DONE · next: elem_3"
    )


async def test_our_log_never_holds_the_text(caplog):
    with caplog.at_level("DEBUG", logger="browser_service"):
        await _with_back(['type "hunter2" into elem_1 again', 'type "hunter2" in vain'], (A, B, A))
    assert "then-step-not-known" in caplog.text and "hunter2" not in caplog.text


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


TODOS = """<style>*{margin:0} input,li,p{display:block;margin:12px;height:30px;width:300px}
 li input{display:inline-block;width:20px;height:20px;margin:0}</style>
<input id="new" placeholder="What needs to be done?"><ul class="todos"></ul><p class="count"></p>
<script>
  const field = document.getElementById('new'), list = document.querySelector('.todos');
  const count = () => { const n = list.querySelectorAll('input:not(:checked)').length;
    document.querySelector('.count').textContent = n + (n === 1 ? ' item' : ' items') + ' left'; };
  list.addEventListener('change', count);
  field.addEventListener('keydown', e => {
    if (e.key !== 'Enter' || !field.value) return;
    list.insertAdjacentHTML('beforeend',
      '<li><input type="checkbox" class="toggle"><span>' + field.value + '</span></li>');
    field.value = ''; count();
  });
</script>"""


@pytest.mark.integration
@pytest.mark.fixture
async def test_the_next_element_is_searched_on_a_page_with_both_entries():
    """Run e2c7bf28: with one entry on the page ``.toggle`` was unique, and the test has two."""
    elements = [
        {
            **TYPE,
            "value": "Buy milk",
            "then": ["press Enter", 'type "Walk the dog" into it', "press Enter"],
        },
        {"id": B, "action": "click", "description": "the checkbox of Buy milk"},
        {"id": C, "action": "get_text", "description": "the counter", "shows": "1 item left"},
    ]
    async with open_page(TODOS) as page:
        service = Service(page, elements, index={3: "#new"})
        first = await service.call("#new", element_index=3, expected_text="What needs to be done?")
        assert found(first) and 'type "Walk the dog" into it' in first.long_term_memory
        await page.keyboard.press("Enter")  # from here the agent's own tools
        await page.locator("#new").fill("Walk the dog")
        await page.keyboard.press("Enter")
        service.index = {3: "#new", 4: "li:nth-child(1) input", 5: "li:nth-child(2) input"}
        second = await service.call(
            "li:nth-child(1) input", element_id=B, element_index=4, row_anchor_text="Buy milk"
        )
        assert found(second), second
        box = page.locator(shipped(second))
        assert await box.count() == 1 and await box.is_checked()
        third = await service.call(".count", element_id=C, expected_text="1 item left")
        assert found(third) and third.is_done
        assert await page.locator(shipped(third)).inner_text() == "1 item left"


@pytest.mark.integration
@pytest.mark.fixture
async def test_our_tool_leaves_the_planned_second_click_to_the_agent():
    first = {**CLICK, "description": "the Next button"}
    year = {
        "id": B,
        "action": "get_text",
        "description": "the year",
        "then": ["click elem_1 again"],
    }
    async with open_page(COUNTER) as page:
        service = Service(page, [first, year, LAST], index={3: "#next"})
        assert found(await service.call("#next", element_index=3, expected_text="Next"))
        assert found(await service.call(".year", element_id=B, expected_text="2026"))
        asked = await service.call("#next", element_index=3, expected_text="Next")
        assert await page.locator("#months").inner_text() == "1"
        assert f"{BACK_HOW}: click elem_1 again · next: elem_3" in asked.long_term_memory
        await page.locator("#next").click()  # the agent's own click, as the line says
        last = await service.call("#months", element_id=C, expected_text="2")
        assert found(last) and await page.locator(shipped(last)).inner_text() == "2"

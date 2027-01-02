"""Discovery types the way the generated test types (plan 2026-12-23, A1), on real Chromium.

The test's ``Fill Text`` is Playwright's ``fill``. browser-use's typing event ends with a made-up blur,
which closes a suggestion list the test would still have open (sweep d23, 15 of 15 runs). So ``fill``
runs first, by index too, and the event only where ``fill`` raises. When the next element of the plan
is typed or selected too, the field is left, as the test's next step leaves it.

    pytest tests/test_agent/test_type_like_the_test.py -m fixture
"""

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from browser_service.agent.registration import _do_interaction
from tests.test_agent.page_service import Service, found, open_page, shipped
from tests.test_agent.test_input_fallback_fill_result import EVENTS, SHAPES, STATE_JS

pytestmark = pytest.mark.integration

V = "Zq131-made-up-7"


def _step(number, action, value="", description="a step", **extra):
    element = {"id": f"elem_{number}", "action": action, "value": value, "description": description}
    return {**element, "group": False, **extra}


# A suggestion list as jQuery UI / typeahead draw it: it opens on input, below the field and over what
# follows, and closes when the field loses the focus.
LISTS = """
<style>
  .f{position:relative;width:260px;height:30px;margin:4px} .f input{width:250px;height:24px}
  ul{position:absolute;top:28px;left:0;width:256px;margin:0;padding:0;background:#fff;z-index:9;
     list-style:none;border:1px solid #888} li{height:26px}
</style>
<div class=f><input id=from aria-label=From></div><div class=f><input id=to aria-label=To></div>
<script>
const NAMES = ['India', 'Indonesia', 'Delhi', 'Denmark'];
for (const box of document.querySelectorAll('input')) {
  const close = () => box.parentElement.querySelectorAll('ul').forEach(u => u.remove());
  box.addEventListener('input', () => {
    close();
    const ul = document.createElement('ul');
    for (const n of NAMES.filter(n => box.value && n.startsWith(box.value))) {
      const li = document.createElement('li'); li.textContent = n;
      li.onmousedown = e => { e.preventDefault(); box.value = n; close(); };
      ul.append(li);
    }
    box.after(ul);
  });
  box.addEventListener('blur', close);
}
</script>"""


async def test_the_list_a_typed_text_opens_is_still_open_for_the_next_click():
    """d23: the option is the plan's next element, a click."""
    async with open_page(LISTS) as page:
        steps = [_step(1, "input", "Ind"), _step(2, "click", description="India in the list")]
        service = Service(page, steps, index={1: "#from", 2: "li"})
        service.index = {1: "#from"}
        typed = await service.call("#from", element_index=1)
        assert found(typed)
        assert typed.metadata["interaction_status"] == "auto_ok"
        assert service.typed == []
        assert await page.locator("li").all_inner_texts() == ["India", "Indonesia"]

        service.index = {1: "#from", 2: "li"}
        picked = await service.call("li", "elem_2", expected_text="India", element_index=2)
        assert found(picked)
        assert await page.locator("#from").input_value() == "India"


async def test_known_limit_a_list_that_listens_to_key_up_does_not_open():
    """A limit, not a wish: ``fill`` presses no key. The test's Fill Text does not open this list either; a test
    that types with Type Text does, and discovery does not see it. Change this when such a list is supported."""
    html = LISTS.replace("addEventListener('input'", "addEventListener('keyup'")
    async with open_page(html) as page:
        await page.locator("#from").press_sequentially("Ind")
        assert await page.locator("li").all_inner_texts() == ["India", "Indonesia"]  # a real list
        await page.locator("#from").fill("")
        await page.locator("#from").blur()

        steps = [_step(1, "input", "Ind"), _step(2, "click", description="India in the list")]
        service = Service(page, steps, index={1: "#from"})
        typed = await service.call("#from", element_index=1)
        assert typed.metadata["interaction_status"] == "auto_ok"
        assert await page.locator("#from").input_value() == "Ind"
        assert service.typed == []
        assert await page.locator("li").count() == 0


@pytest.mark.parametrize("by_index", [True, False], ids=["index", "point"])
async def test_the_field_is_left_when_the_next_step_types_too(by_index):
    """From / To: the open list of From covers To."""
    async with open_page(LISTS) as page:
        steps = [_step(1, "input", "Ind"), _step(2, "input", "De")]
        service = Service(page, steps, index={1: "#from", 2: "#to"})
        for number, field in ((1, "#from"), (2, "#to")):
            index = {"element_index": number} if by_index else {}
            result = await service.call(field, f"elem_{number}", **index)
            assert found(result), result
            assert await page.locator(shipped(result)).get_attribute("id") == field[1:]
        assert await page.locator("#from").input_value() == "Ind"
        assert await page.locator("#to").input_value() == "De"
        # the last step of the plan: nothing follows, so its list stays open
        assert await page.locator("li").all_inner_texts() == ["Delhi", "Denmark"]


TAGS = """<div id=tags></div><input id=tag aria-label=Tag><script>
const box = document.getElementById('tag');
box.addEventListener('input', () => { if (box.value.length < 4) return;
  const chip = document.createElement('span'); chip.className = 'chip'; chip.textContent = box.value;
  document.getElementById('tags').append(chip); box.value = ''; });</script>"""


async def test_a_field_that_takes_its_value_and_empties_itself_is_typed_once():
    async with open_page(TAGS) as page:
        service = Service(page, [_step(1, "input", "milk")], index={1: "#tag"})
        result = await service.call("#tag", element_index=1)
        assert found(result)
        assert await page.locator(".chip").all_inner_texts() == ["milk"]
        assert service.typed == []
        assert "already performed" in result.long_term_memory


# --- one step alone, by index: ``_do_interaction`` with browser-use's event as the second way ---


async def _type(page, value, locator="#t", *, specs=None, node="#t", secrets=None, **kwargs):
    service = Service(page, [_step(1, "input", value)], index={7: node})
    nodes = await service._selector_map()
    session = SimpleNamespace(
        get_element_by_index=AsyncMock(side_effect=nodes.get),
        event_bus=SimpleNamespace(dispatch=service._events),
    )
    performed: set = set()
    with patch("browser_use.browser.events.TypeTextEvent", new=SimpleNamespace):
        out = await _do_interaction(
            session,
            page,
            locator,
            "elem_1",
            7,
            specs or {"elem_1": {"action": "input", "value": value}},
            performed,
            secrets=secrets,
            **kwargs,
        )
    return out, service.typed, performed


@pytest.mark.parametrize("shape_id, html, value", SHAPES, ids=[s[0] for s in SHAPES])
async def test_an_indexed_field_ends_as_fill_leaves_it(shape_id, html, value):
    """maxlength, a mask, an OTP box, a contenteditable: the page is the one the test will be on."""
    async with open_page(EVENTS + html) as page:
        await page.locator("#t").fill(value)
        expected = await page.evaluate(STATE_JS)
    async with open_page(EVENTS + html) as page:
        (_note, status, _, _), typed, performed = await _type(page, value)
        assert await page.evaluate(STATE_JS) == expected
        assert status in ("auto_ok", "auto_partial")
        assert (typed, performed) == ([], {"elem_1"})


async def test_a_field_in_a_frame_is_filled_in_the_frame():
    html = '<input id=t><iframe id=f srcdoc="<input id=t>"></iframe>'
    async with open_page(html) as page:
        (_, status, _, _), typed, _ = await _type(
            page,
            "hello",
            'iframe[id="f"] >>> #t',
            node="iframe >>> #t",
            iframe_context='iframe[id="f"]',
        )
        assert (status, typed) == ("auto_ok", [])
        assert await page.frame_locator("#f").locator("#t").input_value() == "hello"
        assert await page.locator("#t").input_value() == ""


async def test_text_for_a_number_field_goes_to_the_event_once_and_is_not_done(caplog):
    """fill() refuses it at once; the event is the second way, it empties the field and raises nothing."""
    with caplog.at_level(logging.INFO):
        async with open_page("<input id=t type=number>") as page:
            (note, status, _, _), typed, performed = await _type(page, "abc")
            assert (status, typed, performed) == ("auto_failed", ["abc"], set())
            assert "it takes digits only" in note
            assert await page.locator("#t").input_value() == ""
    assert "signal: fill-raised" in caplog.text


async def test_a_field_that_opens_for_the_focus_only_is_typed_by_the_event():
    """The anti-autofill trick: read-only until the focus. fill() waits and raises, the event clicks."""
    html = "<input id=t readonly onfocus=\"this.removeAttribute('readonly')\">"
    async with open_page(html) as page:
        (_, status, _, _), typed, performed = await _type(page, "hello")
        assert (status, typed, performed) == ("auto_ok", ["hello"], {"elem_1"})
        assert await page.locator("#t").input_value() == "hello"


async def test_a_locator_that_matches_two_now_types_into_the_indexed_one():
    async with open_page("<input class=x><input class=x id=t>") as page:
        (_, status, _, _), typed, _ = await _type(page, "hello", ".x")
        assert (status, typed) == ("auto_ok", ["hello"])
        assert await page.locator(".x").evaluate_all("l => l.map(e => e.value)") == ["", "hello"]


@pytest.mark.parametrize(
    "script, kept",
    [
        # a re-render: a new node with the same address and the text
        ("const n = t.cloneNode(); n.value = t.value; t.replaceWith(n);", "hello"),
        # the field gives way to what it stands for
        ("const s = document.createElement('b'); s.textContent = t.value; t.replaceWith(s);", None),
    ],
    ids=["re-rendered", "gone"],
)
async def test_a_field_the_typing_replaces_is_typed_once(script, kept):
    html = (
        "<input id=t><script>const t = document.getElementById('t');"
        f"t.addEventListener('input', () => {{ {script} }});</script>"
    )
    async with open_page(html) as page:
        (_, status, _, _), typed, performed = await _type(page, "hello")
        assert status in ("auto_ok", "auto_partial")
        assert (typed, performed) == ([], {"elem_1"})
        if kept:
            assert await page.locator("#t").input_value() == kept
        else:
            assert await page.locator("b").inner_text() == "hello"


@pytest.mark.parametrize(
    "following, focused",
    [
        ("input", False),
        ("type", False),
        ("select", False),
        ("click", True),
        ("check", True),
        ("get_text", True),
        (None, True),
    ],
)
@pytest.mark.parametrize("locator", ["#t", "label"])
async def test_only_a_typed_or_selected_next_step_leaves_the_field(following, focused, locator):
    specs = {"elem_0": {"action": "input"}, "elem_1": {"action": "input", "value": "hello"}}
    if following:
        specs["elem_2"] = {"action": following}
    async with open_page("<label for=t>Name</label><input id=t>") as page:
        (_, status, _, _), _, _ = await _type(page, "hello", locator, specs=specs)
        assert status in ("auto_ok", "auto_partial")
        assert await page.locator("#t").input_value() == "hello"
        assert await page.evaluate("document.activeElement.id === 't'") is focused


@pytest.mark.parametrize(
    "html, typed_by_event",
    [
        ("<input id=t type=password>", []),
        ("<input id=t type=password readonly onfocus=\"this.removeAttribute('readonly')\">", [V]),
    ],
    ids=["fill", "event"],
)
async def test_a_secret_is_typed_and_never_shown(html, typed_by_event, caplog):
    with caplog.at_level(logging.DEBUG):
        async with open_page(html) as page:
            (note, status, _, sent), typed, _ = await _type(page, "{{PW}}", secrets={"PW": V})
            assert await page.locator("#t").input_value() == V
            assert await page.locator("#t").get_attribute("nlrf-secret") == ""
    assert (status, sent, typed) == ("auto_ok", "{{PW}}", typed_by_event)
    assert "<PW>" in note
    assert V not in note
    assert V not in caplog.text

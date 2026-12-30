"""``check`` / ``uncheck``: the state is read, clicked only when it differs, and read again (plan 2026-12-23, C2).

A blind click unticks a box that is ticked already, and a click on a <label> that belongs to no box ticks
nothing (d19). Playwright's own ``check()`` waits for a visible input and so fails on most styled boxes; the
click acts on all of them. Radios, switches and labels tied to a box count as boxes; a toggle button
(aria-pressed) stays the plain click it was. Everything runs on real pages, the first tests on the full
cascade.

    pytest tests/test_agent/test_box_steps_live.py -m fixture
"""

import asyncio
import contextlib
import logging
from unittest.mock import patch

import pytest
from playwright.async_api import Error

from browser_service.agent.registration import _do_interaction
from browser_service.config import config
from tests.test_agent.page_service import Service, found, open_page

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

HEAD = """<style>*{margin:0} body{padding:40px;font:16px sans-serif} .row{margin:20px 0;position:relative;
height:40px} label,button{display:inline-block;height:30px;min-width:60px}
.slider{display:inline-block;width:50px;height:26px;background:#999}</style>
<script>let clicks = 0; addEventListener('click', () => clicks++, true);</script><h1>Join</h1>"""
AFTER = '<div class="row"><p class="end">The end</p></div>'


def _switch(delay=0):
    flip = "b.setAttribute('aria-checked', b.getAttribute('aria-checked') !== 'true')"
    return (
        f'<button id="b" role="switch" aria-checked="STATE" aria-label="Terms" '
        f'onclick="const b = this; setTimeout(() => {flip}, {delay})">x</button>'
    )


# Libraries that draw their own box over the input and listen there: a click event on the input is undone.
# The shapes of iCheck 1 (AdminLTE 2) and Bootstrap Toggle 2, written by hand.
ICHECK = """<label class="lab"><div style="position:relative;display:inline-block;width:22px;height:22px;
background:#ddd"><input type="checkbox" id="b" CHECKED style="position:absolute;top:-20%;left:-20%;width:140%;
height:140%;opacity:0"><ins style="position:absolute;top:-20%;left:-20%;width:140%;height:140%"></ins></div>
Terms</label><script>{
  const input = document.getElementById('b'), flip = e => { input.checked = !input.checked; stop(e); };
  const stop = e => { e.stopPropagation(); e.preventDefault(); };
  document.querySelector('ins').onclick = flip; document.querySelector('.lab').onclick = flip;
  input.onclick = stop; }</script>"""
TOGGLE = """<div class="toggle" style="position:relative;width:80px;height:34px;overflow:hidden"><input
type="checkbox" id="b" CHECKED style="position:absolute;opacity:0;width:80px;height:34px"><div style="position:
absolute;top:0;left:0;width:200%;height:100%;background:#cde">Terms</div></div><script>{
  const input = document.getElementById('b');
  document.querySelector('.toggle').onclick = e => { input.checked = !input.checked; e.preventDefault(); };
}</script>"""

# name -> (the page's row, what the agent points at, whether that has a number)
SHAPES = {
    "plain": ('<input id="b" type="checkbox" CHECKED><label for="b">Terms</label>', "#b", True),
    "in-label": ('<label><input id="b" type="checkbox" CHECKED> Terms</label>', "#b", True),
    "its-label": (
        '<input id="b" type="checkbox" CHECKED><label for="b">Terms</label>',
        "label",
        True,
    ),
    "zero-size": (
        '<label class="sw"><input id="b" type="checkbox" CHECKED style="position:absolute;opacity:0;'
        'width:0;height:0"><span class="slider"></span> Terms</label>',
        ".slider",
        False,
    ),
    "not-displayed": (
        '<input id="b" type="checkbox" CHECKED style="display:none"><label for="b">Terms</label>',
        "label",
        True,
    ),
    "icheck-box": (ICHECK, "#b", True),
    "icheck-row": (ICHECK, ".lab", True),
    "icheck-drawn": (ICHECK, "ins", False),
    "bootstrap-toggle": (TOGGLE, "#b", True),
    "switch": (_switch(), "#b", True),
    "slow-switch": (_switch(700), "#b", True),
    "drawn-by-role": (
        '<div id="b" role="checkbox" aria-checked="STATE" tabindex="0" style="width:120px;height:30px" '
        "onclick=\"this.setAttribute('aria-checked', this.getAttribute('aria-checked') !== 'true')\">"
        "Terms</div>",
        "#b",
        True,
    ),
    "radio": (
        '<label><input type="radio" name="r" id="a"> Free</label>'
        '<label><input id="b" type="radio" name="r" CHECKED> Terms</label>',
        "#b",
        True,
    ),
}
# A click on a label is two click events: the browser sends the second to the label's box. (A label whose box
# can be clicked is not clicked itself: its box ships.)
CLICKS = {"zero-size": 2, "not-displayed": 2}
TICKED = """e => e.localName === 'input' ? e.checked : e.getAttribute('aria-checked') === 'true'"""


def _page(row, ticked):
    row = row.replace("CHECKED", "checked" if ticked else "").replace("STATE", str(ticked).lower())
    return f'{HEAD}<div class="row">{row}</div>{AFTER}'


def _steps(action, description="the Terms checkbox"):
    return [
        {"id": "elem_1", "action": action, "description": description},
        {"id": "elem_2", "action": "get_text", "description": "the last line"},
    ]


async def _tick(page, shape, action):
    _, at, numbered = SHAPES[shape]
    service = Service(page, _steps(action), index={5: at} if numbered else {})
    number = {"element_index": 5} if numbered else {}
    return service, await service.call(at, expected_text="Terms", **number)


@pytest.mark.parametrize("ticked", [False, True], ids=["differs", "ticked-already"])
@pytest.mark.parametrize("shape", SHAPES)
async def test_check_ticks_a_box_once_and_leaves_a_ticked_one_alone(shape, ticked):
    async with open_page(_page(SHAPES[shape][0], ticked)) as page:
        _, result = await _tick(page, shape, "check")
        assert found(result), result.extracted_content
        assert await page.locator("#b").evaluate(TICKED) is True
        assert await page.evaluate("clicks") == (0 if ticked else CLICKS.get(shape, 1))
        assert result.metadata["interaction_status"] == "auto_ok"
        assert result.long_term_memory.startswith("elem_1 ✅ check performed · validated = ")
        assert result.long_term_memory.endswith(" · DONE · next: elem_2")


@pytest.mark.parametrize("ticked", [True, False], ids=["differs", "clear-already"])
@pytest.mark.parametrize("shape", [s for s in SHAPES if s != "radio"])
async def test_uncheck_is_the_same_the_other_way(shape, ticked):
    async with open_page(_page(SHAPES[shape][0], ticked)) as page:
        _, result = await _tick(page, shape, "uncheck")
        assert found(result), result.extracted_content
        assert await page.locator("#b").evaluate(TICKED) is False
        assert await page.evaluate("clicks") == (CLICKS.get(shape, 1) if ticked else 0)
        assert result.long_term_memory.startswith("elem_1 ✅ uncheck performed · validated = ")


@pytest.mark.parametrize(
    "label, numbered",
    [
        ("<label>Terms</label>", True),
        ("<label>Terms</label>", False),
        ('<label for="x">Terms</label>', True),
        ('<label for="x">Terms</label>', False),
        ("Terms", True),  # by its place only: refused, as a click step is
    ],
)
async def test_the_box_beside_words_that_belong_to_nothing_is_found_at_once(label, numbered):
    """d19: the words name a <label> tied to nothing; the box the agent pointed at ships."""
    async with open_page(_page(f'<input id="b" type="checkbox">{label}', False)) as page:
        service = Service(page, _steps("check"), index={5: "#b"} if numbered else {})
        number = {"element_index": 5} if numbered else {}
        result = await service.call("#b", expected_text="Terms", **number)
        assert found(result), result.extracted_content
        assert await page.locator("#b").is_checked()


async def test_a_group_of_boxes_still_ships_and_none_is_ticked():
    row = "<ul>{}</ul>".format('<li><input class="c" type="checkbox"> Terms</li>' * 3)
    async with open_page(_page(row, False)) as page:
        steps = _steps("check", "all the checkboxes")
        service = Service(page, [{**steps[0], "group": True}, steps[1]], index={5: ".c"})
        result = await service.call(
            ".c", element_index=5, is_collection=True, candidate_locator="css=input.c"
        )
        assert found(result), result.extracted_content
        assert "check NOT performed: it could not be read" in result.long_term_memory
        assert await page.evaluate("clicks") == 0


async def test_a_drawn_switch_without_words_is_ticked():
    row = (
        '<label class="sw"><input id="b" type="checkbox" style="position:absolute;opacity:0;width:0;'
        'height:0"><span class="slider"></span></label><span>Terms</span>'
    )
    async with open_page(_page(row, False)) as page:
        result = await Service(page, _steps("check")).call(".slider")
        assert found(result), result.extracted_content
        assert await page.locator("#b").is_checked()


async def test_a_ticked_radio_is_left_alone_by_uncheck():
    """No click unticks a radio: said so, and the run goes on."""
    async with open_page(_page(SHAPES["radio"][0], True)) as page:
        service, result = await _tick(page, "radio", "uncheck")
        assert found(result) and await page.evaluate("clicks") == 0
        assert (
            "elem_1 ⚠️ uncheck NOT performed: a ticked radio button cannot be unticked by a click, "
            "it was left alone · validated = "
        ) in result.long_term_memory
        assert result.long_term_memory.endswith(" · next: elem_2")
        assert "left alone" in result.extracted_content
    async with open_page(_page(SHAPES["radio"][0], False)) as page:
        _, result = await _tick(page, "radio", "uncheck")
        assert "✅ uncheck performed" in result.long_term_memory


async def test_a_toggle_button_stays_a_plain_click():
    """aria-pressed: clicked once whatever its state is, as the generated Click does."""
    toggle = (
        '<button id="b" aria-pressed="true" onclick="this.setAttribute(\'aria-pressed\', '
        "this.getAttribute('aria-pressed') !== 'true')\">Terms</button>"
    )
    async with open_page(_page(toggle, False)) as page:
        service = Service(page, _steps("check", "the Terms toggle"), index={5: "#b"})
        for _ in range(2):  # a second call clicks nothing
            result = await service.call("#b", element_index=5, expected_text="Terms")
            assert found(result) or "already performed" in result.long_term_memory
            assert await page.evaluate("clicks") == 1
            assert await page.locator("#b").get_attribute("aria-pressed") == "false"


async def test_a_state_that_did_not_change_is_said_and_never_clicked_twice():
    stuck = '<input id="b" type="checkbox" onclick="event.preventDefault()"><label for="b">Terms</label>'
    async with open_page(_page(stuck, False)) as page:
        service, first = await _tick(page, "plain", "check")
        why = "check NOT performed: it was clicked once and is still not ticked; do not click it again"
        assert f"elem_1 ⚠️ {why} · validated = " in first.long_term_memory
        assert first.long_term_memory.endswith(" · next: elem_2")
        assert "DONE" not in first.long_term_memory and "✅ check" not in first.long_term_memory
        assert why in first.extracted_content
        assert first.metadata["interaction_status"] == "auto_failed"
        again = await service.call("#b", element_index=5, expected_text="Terms")
        assert await page.evaluate("clicks") == 1
        assert "performed" not in again.long_term_memory
        assert again.long_term_memory.endswith(" · next: elem_2")


@pytest.mark.parametrize(
    "row, at",
    [
        ('<input id="b" type="checkbox"><label class="t">Terms</label>', ".t"),
        ('<label class="t" for="mail">Terms</label><input id="mail">', ".t"),
        ('<button class="t" onclick="clicks += 10">Terms</button>', ".t"),
        (
            '<label><input id="b" type="checkbox"> I read the <a class="t" href="#x">Terms</a></label>',
            ".t",
        ),
        ('<input class="t" placeholder="Terms">', ".t"),
    ],
    ids=["label-of-nothing", "label-of-a-field", "button", "link-in-its-label", "text-field"],
)
async def test_what_is_no_box_is_refused_and_never_clicked(row, at, caplog):
    """d19: a <label> beside the box, tied to nothing."""
    async with open_page(_page(row, False)) as page:
        service = Service(page, _steps("check"), index={5: at})
        with caplog.at_level(logging.INFO):
            first = await service.call(at, element_index=5, expected_text="Terms")
            second = await service.call(at, element_index=5, expected_text="Terms")
        assert not found(first) and not found(second)
        assert first.error and "Point at the" in first.error
        assert "recorded as NOT FOUND" in second.extracted_content and second.error is None
        assert await page.evaluate("clicks") == 0
        assert "(signal: " in caplog.text


async def test_the_label_of_nothing_is_not_clicked_without_the_fitness_rules():
    """ENABLE_ACTION_FIT=false: nothing judges the pick, the action still does."""
    row = '<input id="b" type="checkbox"><label class="t">Terms</label>'
    async with open_page(_page(row, False)) as page:
        with patch.object(config.locator, "enable_action_fit", False):
            service = Service(page, _steps("check"), index={5: ".t"})
            result = await service.call(".t", element_index=5, expected_text="Terms")
        assert found(result), result.extracted_content
        assert "check NOT performed: it is no checkbox" in result.long_term_memory
        assert not await page.locator("#b").is_checked()
        assert await page.evaluate("clicks") == 0


async def test_a_drawn_part_nobody_listens_on_is_clicked_as_the_test_clicks_it():
    """The box stays as it is, and the test's own line says the same."""
    row = (
        '<input id="b" type="checkbox" style="width:20px;height:20px"><span style="position:absolute;'
        'left:0;top:0;width:24px;height:24px;background:#ddd"></span>'
        '<label for="b" style="margin-left:20px">Terms</label>'
    )
    async with open_page(_page(row, False)) as page:
        service = Service(page, _steps("check"), index={5: "#b"})
        result = await service.call("#b", element_index=5, expected_text="Terms")
        assert found(result) and await page.evaluate("clicks") == 1
        assert "it was clicked once and is still not ticked" in result.long_term_memory
        with pytest.raises(Error, match="did not change its state"):
            await page.locator("#b").check(force=True)


# --- the action alone: frame, cover, disabled, replaced ---------------------------------------------


# The page's own hit test in the middle of the box: nothing lies over it.
ON_TOP = """e => { const r = e.getBoundingClientRect();
return document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2) === e }"""


async def _act(page, locator, action="check", refused=None, performed=None, **kw):
    performed = set() if performed is None else performed
    note, status, _, _ = await _do_interaction(
        None,
        page,
        locator,
        "elem_1",
        None,
        {"elem_1": {"action": action, "value": ""}},
        performed,
        refused_actions=refused if refused is not None else set(),
        **kw,
    )
    return note, status, performed


async def test_in_a_frame_the_frames_box_is_ticked_and_not_its_twin():
    inner = (
        "<script>let clicks = 0; addEventListener('click', () => clicks++, true)</script>"
        "<label><input id=b type=checkbox style='opacity:0;width:0;height:0'>Terms</label>"
    )
    html = f'<input id="b" type="checkbox"><iframe id="f" srcdoc="{inner}"></iframe>'
    async with open_page(html) as page:
        frame = 'iframe[id="f"]'
        _, status, performed = await _act(page, f"{frame} >>> id=b", iframe_context=frame)
        assert (status, performed) == ("auto_ok", {"elem_1"})
        assert await page.frame_locator(frame).locator("#b").is_checked()
        assert await page.frames[1].evaluate("clicks") == 1
        assert not await page.locator("#b").is_checked()


BAR = "left:0;top:0;width:100%;height:200px;background:#fff"
COVERS = {
    "bar-with-a-button": f'<div style="position:fixed;{BAR}">We use cookies <button>Fine</button></div>',
    "bar-of-words": f'<div style="position:fixed;{BAR}">We use cookies</div>',
    "bar-that-scrolls": f'<div style="position:absolute;{BAR}">We use cookies</div>',
    "bubble": '<div style="position:fixed;left:30px;top:70px;width:40px;height:40px;background:#fff">?</div>',
    "modal": '<div style="position:fixed;inset:0;background:#0008"><div style="margin:20px;width:400px;'
    'height:200px;background:#fff"><p>Stay signed in?</p><button>Yes</button></div></div>',
    "modal-of-words": '<div style="position:fixed;inset:0;background:#0008"><p>Loading</p></div>',
}


@pytest.mark.parametrize("root", ["{}", '<div id="app">{}</div>'], ids=["body", "one-root"])
@pytest.mark.parametrize("cover", COVERS)
async def test_what_covers_the_box_is_not_clicked(cover, root):
    """A forced click would land on the cookie bar; the box itself is pressed instead. In a page with one
    root the box can be the only control of the element that holds it and the bar."""
    html = root.format(f'<input id="b" type="checkbox">{COVERS[cover]}')
    async with open_page(HEAD + html) as page:
        assert not await page.locator("#b").evaluate(ON_TOP)
        _, status, _ = await _act(page, "id=b")
        assert status == "auto_ok" and await page.locator("#b").is_checked()
        assert await page.evaluate("clicks") == 1  # the box's own, so none on the cover


LATE = """onclick="const end = Date.now() + BUSY; while (Date.now() < end); const s = document.getElementById('b');
setTimeout(() => s.setAttribute('aria-checked', s.getAttribute('aria-checked') !== 'true'), 1000)" """


@pytest.mark.parametrize(
    "html",
    [
        f'<button id="b" role="switch" aria-checked="false" {LATE.replace("BUSY", "5100")}>x</button>',
        f'<div {LATE.replace("BUSY", "2500")} style="position:relative;width:60px;height:30px"><button '
        'id="b" role="switch" aria-checked="false" style="width:60px;height:30px"></button><span style="'
        'position:absolute;inset:0;background:#ddd"></span></div>',
    ],
    ids=["normal-click", "through-its-own-cover"],
)
async def test_a_click_that_landed_and_raised_is_not_made_again(html):
    """The box's script keeps the page busy, so Playwright gives up on a click that landed; the state
    changes a second later. Read at once it looks untouched."""
    async with open_page(HEAD + html) as page:
        note, status, performed = await _act(page, "id=b")
        assert await page.evaluate("clicks") == 1
        assert (status, performed) == ("auto_ok", {"elem_1"}), note


async def test_a_switch_that_opens_a_slow_page_asks_the_site_once():
    async with open_page() as page:
        asked = []
        switch = (
            '<button id="b" role="switch" aria-checked="false" style="width:80px;height:30px" '
            "onclick=\"location.href='https://shop.test/toggle'\">x</button>"
        )

        async def serve(route):
            if "toggle" in route.request.url:
                asked.append(route.request.url)
                await asyncio.sleep(7)
            with contextlib.suppress(Error):  # the test may be over
                await route.fulfill(body=switch, content_type="text/html")

        await page.route("**/shop.test/**", serve)
        await page.goto("https://shop.test/list")
        performed, refused = set(), set()
        for _ in range(2):
            note, *_ = await _act(page, "id=b", refused=refused, performed=performed)
            assert "NOT performed" not in note
            await page.wait_for_url("**/toggle")
        assert len(asked) == 1


@pytest.mark.parametrize(
    "html",
    [
        "<input id=b type=checkbox disabled>",
        "<fieldset disabled><input id=b type=checkbox></fieldset>",
        "<div aria-disabled=true><span id=b role=checkbox aria-checked=false>Terms</span></div>",
    ],
    ids=["input", "fieldset", "aria"],
)
async def test_a_disabled_box_is_not_clicked(html):
    async with open_page(HEAD + html) as page:
        note, status, performed = await _act(page, "id=b")
        assert note == "\n⚠️ check NOT performed: it is disabled"
        assert (status, performed) == ("auto_failed", set())
        assert await page.evaluate("clicks") == 0


async def test_a_disabled_box_that_is_right_already_is_done():
    async with open_page("<input id=b type=checkbox disabled checked>") as page:
        note, status, performed = await _act(page, "id=b")
        assert (status, performed) == ("auto_ok", {"elem_1"}) and "already ticked" in note


async def test_a_box_the_page_draws_anew_on_the_click_is_read_again():
    """A framework that replaces the node: the state is read off the new one."""
    html = """<div id=root></div><script>
      const draw = on => { root.innerHTML = `<input id=b type=checkbox ${on ? 'checked' : ''}>`;
        b.onclick = e => { e.preventDefault(); setTimeout(() => draw(!on), 200); }; };
      const root = document.getElementById('root'); draw(false);</script>"""
    async with open_page(html) as page:
        _, status, performed = await _act(page, "id=b")
        assert (status, performed) == ("auto_ok", {"elem_1"})


async def test_a_box_that_is_gone_before_the_action_is_not_performed():
    async with open_page("<p>x</p>") as page:
        note, status, performed = await _act(page, "id=b")
        assert note.startswith("\n⚠️ check NOT performed: it could not be read")
        assert (status, performed) == ("auto_failed", set())


async def test_a_box_that_leaves_with_the_click_counts_as_clicked():
    """The page moved on: the one click was made, its state cannot be read, nothing is clicked again."""
    html = "<input id=b type=checkbox onclick=\"document.body.innerHTML = '<p>Saved</p>'\">"
    async with open_page(html) as page:
        note, status, performed = await _act(page, "id=b")
        assert (status, performed) == ("auto_partial", {"elem_1"})
        assert "its state could not be read again" in note


async def test_the_states_around_the_wait_are_final():
    """Unchanged and an un-tickable radio join the refused actions: a later call does nothing."""
    refused = set()
    async with open_page(HEAD + "<input id=b type=radio checked>") as page:
        assert (await _act(page, "id=b", "uncheck", refused))[1] == "auto_failed"
        assert refused == {"elem_1"}
        assert (await _act(page, "id=b", "uncheck", refused))[1] == "not_applicable"
        assert await page.evaluate("clicks") == 0

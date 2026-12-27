"""``hover`` is performed, and an indexed element above the view is scrolled to once (plan 2026-12-23, C4).

Hover: the plan's "Hover" was only located, so a submenu that opens on hover was closed when its entry was
searched. One ``hover()``, never forced: the pointer stays, what it opened stays open.

Scroll: a call that named a valid number was refused three times because its box was above the view (d24:
y = -151). The element is scrolled into view, its box is read again, then the same checks run; what cannot
be brought into view gets the same reply as before.

    pytest tests/test_agent/test_hover_and_scroll_live.py -m fixture
"""

import logging

import pytest

from browser_service.agent.registration import _do_interaction
from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

HEAD = """<style>*{margin:0;padding:0} body{padding:40px;font:16px sans-serif} li{list-style:none}
.menu,.figure{width:200px;height:40px;margin-bottom:60px;position:relative}
.sub{display:none;position:absolute;top:40px;left:0;width:200px} .sub a{display:block;height:30px}
.menu:hover .sub,.figure:hover .sub{display:block}</style>
<script>let over = 0, clicks = 0; addEventListener('click', () => clicks++, true);
addEventListener('mouseover', e => { if (e.target.closest('.menu,.figure')) over++; }, true);</script>
<h1>Shop</h1>"""
SUB = '<div class="sub"><a class="phones" href="#p">Phones</a><a href="#t">Tablets</a></div>'
PIXEL = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
TAIL = '<p class="end">The end</p>'


def _steps(description="the Products menu", **extra):
    return [
        {"id": "elem_1", "action": "hover", "description": description, **extra},
        {"id": "elem_2", "action": "click", "description": "the Phones entry"},
        {"id": "elem_3", "action": "get_text", "description": "the last line"},
    ]


# name -> (the page, what the agent points at, whether that has a number, the text it sends)
MENUS = {
    "link-in-an-entry": (
        f'<ul><li class="menu"><a class="t" href="#">Products</a>{SUB}</li></ul>',
        ".t",
        True,
        "Products",
    ),
    "plain-text": (
        f'<div class="menu"><span class="t">Products</span>{SUB}</div>',
        ".t",
        False,
        "Products",
    ),
    "button": (
        f'<div class="menu"><button class="t">Products</button>{SUB}</div>',
        ".t",
        True,
        "Products",
    ),
    "picture-by-its-place": (
        f'<div class="figure"><img class="t" src="{PIXEL}" width="100" height="40" alt="avatar">{SUB}</div>',
        ".t",
        False,
        None,
    ),
}


@pytest.mark.parametrize("name", MENUS)
async def test_the_submenu_is_open_when_the_next_element_is_searched(name):
    """NLRF keeps ``locate_only`` beside a hover (it reads nothing): it is performed and DONE all the same."""
    html, at, numbered, words = MENUS[name]
    async with open_page(HEAD + html + TAIL) as page:
        assert not await page.locator(".phones").is_visible()
        service = Service(page, _steps(locate_only=True), index={5: at} if numbered else {})
        number = {"element_index": 5} if numbered else {}
        first = await service.call(at, expected_text=words, **number)
        assert found(first), first.extracted_content
        assert "elem_1 ✅ hover performed · validated = " in first.long_term_memory
        assert first.long_term_memory.endswith(" · DONE · next: elem_2")
        assert await page.locator(".phones").is_visible()
        assert await page.evaluate("clicks") == 0
        service.index = {7: ".phones"}
        second = await service.call(".phones", "elem_2", element_index=7, expected_text="Phones")
        assert found(second), second.extracted_content
        assert await page.evaluate("location.hash") == "#p"


@pytest.mark.parametrize(
    "at, candidate, opens",
    [
        (".menu", None, True),  # the entry has the number, its words name the link inside
        (
            ".t",
            "css=li.menu",
            True,
        ),  # the link has the number, the locator names the entry around it
        (".other", None, False),  # another entry: hovering the named one opens a different menu
    ],
    ids=["around", "inside", "another"],
)
async def test_the_pick_may_be_the_entry_or_what_the_pointer_lands_on_in_it(at, candidate, opens):
    """The pointer over the link is over its entry too, so either opens the menu."""
    html = f'<ul><li class="menu"><a class="t" href="#">Products</a>{SUB}</li><li class="other">Help</li></ul>'
    async with open_page(
        HEAD + "<style>.t{display:block;height:40px}</style>" + html + TAIL
    ) as page:
        service = Service(page, _steps(), index={5: at})
        result = await service.call(
            at, element_index=5, expected_text="Products", candidate_locator=candidate
        )
        assert found(result) is opens, result.extracted_content
        assert await page.locator(".phones").is_visible() is opens


async def test_a_hover_and_a_read_of_one_element_are_two_steps():
    """NLRF sends both under one description: the hover may be found by its words, the read never."""
    async with open_page(
        HEAD + f'<div class="menu"><b class="t">12.00</b>{SUB}</div>' + TAIL
    ) as page:
        read = {"id": "elem_2", "action": "get_text", "description": "the price", "shows": "12.00"}
        service = Service(page, [_steps("the price")[0], read], index={5: ".t"})
        first = await service.call(".t", element_index=5, expected_text="12.00")
        assert first.long_term_memory.endswith(" · DONE · next: elem_2")
        second = await service.call(".t", "elem_2", element_index=5, expected_text="12.00")
        assert second.is_done and found(second), second.extracted_content
        assert "12.00" not in shipped(second)
        assert await page.locator(shipped(second)).inner_text() == "12.00"


async def test_a_second_call_moves_nothing():
    html, at, _, words = MENUS["link-in-an-entry"]
    async with open_page(HEAD + html + TAIL) as page:
        service = Service(page, _steps(), index={5: at})
        await service.call(at, element_index=5, expected_text=words)
        before = await page.evaluate("over")
        await page.mouse.move(900, 900)
        again = await service.call(at, element_index=5, expected_text=words)
        assert "elem_1 ✅ already performed" in again.long_term_memory
        assert await page.evaluate("over") == before and before > 0


async def test_an_older_caller_that_only_locates_a_hover_sees_no_change():
    html, at, _, words = MENUS["link-in-an-entry"]
    async with open_page(HEAD + html + TAIL) as page:
        steps = _steps()
        steps[0].update(action="get_text", locate_only=True)
        service = Service(page, steps, index={5: at})
        result = await service.call(at, element_index=5, expected_text=words)
        assert found(result) and await page.evaluate("over") == 0
        assert result.long_term_memory.endswith(
            " · locator stored, no action performed · next: elem_2"
        )


# --- the action alone ------------------------------------------------------------------------------


async def _act(page, locator, **kw):
    performed = set()
    note, status, _, _ = await _do_interaction(
        None, page, locator, "elem_1", None, {"elem_1": {"action": "hover"}}, performed, **kw
    )
    return note, status, performed


async def test_a_covered_element_is_not_hovered_and_the_cover_stays():
    """No force: the pointer would rest on the cover and open nothing."""
    html = f'<div class="menu" id="m">Products{SUB}</div>'
    cover = '<div style="position:fixed;inset:0;background:#fff">We use cookies</div>'
    async with open_page(HEAD + html + cover) as page:
        note, status, performed = await _act(page, "id=m")
        assert note == "\n⚠️ hover NOT performed: the pointer could not rest on it (TimeoutError)"
        assert (status, performed) == ("auto_failed", set())
        assert await page.evaluate("over") == 0


async def test_in_a_frame_the_frames_element_is_hovered():
    inner = "<b id=m onmouseover=&quot;this.dataset.over=1&quot;>Menu</b>"
    html = f'<b id="m" onmouseover="this.dataset.over=1">Menu</b><iframe id="i" srcdoc="{inner}"></iframe>'
    async with open_page(html) as page:
        frame = 'iframe[id="i"]'
        assert (await _act(page, f"{frame} >>> id=m", iframe_context=frame))[1] == "auto_ok"
        inside = page.frame_locator(frame).locator("#m")
        assert await inside.get_attribute("data-over") == "1"
        assert await page.locator("#m").get_attribute("data-over") is None


async def test_a_disabled_button_is_hovered_too():
    """A tooltip says why it is disabled; the test's Hover asks for no enabled element either."""
    html = '<div class="menu"><button id="m" disabled>Pay</button><div class="sub">Log in first</div></div>'
    async with open_page(HEAD + html) as page:
        assert (await _act(page, "id=m"))[1] == "auto_ok"
        assert await page.locator(".sub").is_visible()


async def test_an_element_drawn_anew_before_the_hover_is_the_one_hovered():
    async with open_page(
        HEAD + f'<div id="r"><div class="menu" id="m">Old{SUB}</div></div>'
    ) as page:
        await page.evaluate("r.innerHTML = r.innerHTML.replace('Old', 'New')")
        assert (await _act(page, "id=m"))[1] == "auto_ok"
        assert await page.locator(".phones").is_visible()


# --- above the view --------------------------------------------------------------------------------

LONG = (
    "<style>*{margin:0} body{height:4000px;padding:20px} button,p,a,input{display:block;height:30px;width:200px;"
    'margin-bottom:20px}</style><button class="buy" onclick="this.dataset.hit = 1">Buy now</button>'
    '<p class="total">Total 12.00</p><input type="checkbox" id="b">'
)


async def _above(page, steps, at, **params):
    """The page is scrolled down before the call: the element's box is above the view."""
    await page.evaluate("scrollTo(0, 900)")
    service = Service(page, steps, index={5: at})
    box = await page.locator(at).bounding_box()
    assert box["y"] < 0
    return service, await service.call((900, 500), element_index=5, **params)


def _one(action, description, **extra):
    return [
        {"id": "elem_1", "action": action, "description": description, **extra},
        {"id": "elem_2", "action": "get_text", "description": "the last line"},
    ]


async def test_an_indexed_element_above_the_view_is_scrolled_to_and_acted_on(caplog):
    async with open_page(LONG) as page:
        with caplog.at_level(logging.INFO):
            _, result = await _above(
                page, _one("click", "the Buy now button"), ".buy", expected_text="Buy now"
            )
        assert found(result), result.extracted_content
        assert await page.locator(".buy").get_attribute("data-hit") == "1"
        assert caplog.text.count("(signal: scrolled-into-view)") == 1


@pytest.mark.parametrize(
    "action, at, words",
    [
        ("get_text", ".total", "Total 12.00"),
        ("check", "#b", None),
        ("hover", ".total", "Total 12.00"),
    ],
)
async def test_every_kind_of_step_takes_part(action, at, words):
    async with open_page(LONG) as page:
        _, result = await _above(page, _one(action, "the thing"), at, expected_text=words)
        assert found(result), result.extracted_content
        same = "(e, sel) => e === document.querySelector(sel)"
        assert await page.locator(shipped(result)).evaluate(same, at)


async def test_an_element_that_cannot_be_brought_into_view_gets_the_old_reply():
    """Parked at the left of the page for good: scrolled once, still outside."""
    html = '<button class="buy" style="position:absolute;left:-9999px">Buy now</button><p>x</p>'
    async with open_page(html) as page:
        service = Service(page, _one("click", "the Buy now button"), index={5: ".buy"})
        result = await service.call((900, 500), element_index=5, expected_text="Buy now")
        assert not found(result)
        assert (
            "The element is outside the visible page: scroll to it, then call again" in result.error
        )


async def test_an_element_in_a_frame_above_the_view():
    inner = "<button class=buy onclick=&quot;this.dataset.hit = 1&quot;>Buy now</button>"
    html = (
        '<style>*{margin:0} body{height:4000px}</style><button class="buy">Buy now</button>'
        f'<iframe id="i" style="width:400px;height:200px" srcdoc="{inner}"></iframe>'
    )
    async with open_page(html) as page:
        frame = 'iframe[id="i"]'
        inside = page.frame_locator(frame).locator(".buy")
        await inside.wait_for()
        await page.evaluate("scrollTo(0, 900)")
        service = Service(
            page, _one("click", "the Buy now button"), index={5: f"{frame} >>> .buy", 6: frame}
        )
        result = await service.call((900, 500), element_index=5, expected_text="Buy now")
        assert found(result), result.extracted_content
        assert shipped(result).startswith(f"{frame} >>> ")
        assert await inside.get_attribute("data-hit") == "1"


async def test_an_element_in_the_view_is_not_scrolled(caplog):
    async with open_page(LONG) as page:
        service = Service(page, _one("click", "the Buy now button"), index={5: ".buy"})
        with caplog.at_level(logging.INFO):
            result = await service.call(".buy", element_index=5, expected_text="Buy now")
        assert found(result) and await page.evaluate("scrollY") == 0
        assert "scrolled-into-view" not in caplog.text


async def test_an_element_below_the_view_is_left_to_the_finder_as_before(caplog):
    """Only the refused case changes: a number below the view was found already."""
    html = '<div style="height:3000px"></div><button class="buy" onclick="this.dataset.hit = 1">Buy now</button>'
    async with open_page(html) as page:
        service = Service(page, _one("click", "the Buy now button"), index={5: ".buy"})
        with caplog.at_level(logging.INFO):
            result = await service.call((900, 500), element_index=5, expected_text="Buy now")
        assert found(result) and "scrolled-into-view" not in caplog.text
        assert await page.locator(".buy").get_attribute("data-hit") == "1"

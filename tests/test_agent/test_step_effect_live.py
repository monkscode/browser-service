"""What a performed step did: a change that was SEEN reaches the model, everything reaches the log (step 1e).

"Nothing changed" is never said to the model: read from the page, 9 of 9 real changes looked like nothing,
and a model that hears it clicks again and flips a toggle back. Nothing seen = the line of before, character
for character. Everything here runs the registered action on real pages.

    pytest tests/test_agent/test_step_effect_live.py -m fixture
"""

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from browser_service.agent.step_effect import look_before, seen_after
from tests.test_agent.page_service import Service, open_page

live = [pytest.mark.integration, pytest.mark.fixture]

CSS = """<!doctype html><style>*{margin:0} body{padding:40px;font:16px sans-serif}
a,button,input,p,label,select{display:block;height:30px;min-width:80px;margin-bottom:16px}</style>"""
NOTHING = "no address, tab or tick change seen"
NOT_SHOWN = "the address changed, in a part that is not shown"


@asynccontextmanager
async def shop(first):
    """A page at shop.test/start that shows ``first``; any other address there shows a heading."""

    async def serve(route):
        body = first if urlsplit(route.request.url).path == "/start" else "<h1>Next</h1>"
        await route.fulfill(body=CSS + body, content_type="text/html")

    async with open_page() as page:
        await page.context.route("https://shop.test/**", serve)
        await page.goto("https://shop.test/start")
        yield page


def _service(page, action, at, value="", secrets=None):
    steps = [
        {"id": "elem_1", "action": action, "description": "the Go control", "value": value},
        {"id": "elem_2", "action": "get_text", "description": "the last line"},
    ]
    frame = {1: "iframe"} if ">>>" in at else {}
    return Service(page, steps, index={**frame, 5: at}, secrets=secrets)


def _logged(caplog):
    lines = [r.getMessage() for r in caplog.records if "(signal: step-effect)" in r.getMessage()]
    return [
        line.partition(" performed: ")[2].removesuffix(" (signal: step-effect)") for line in lines
    ]


async def _step(page, caplog, action="click", at="#b", value="", secrets=None):
    """(what the memory line gained, what the log says) of one performed step."""
    with caplog.at_level(logging.INFO):
        result = await _service(page, action, at, value, secrets).call(
            at, element_index=5, expected_text="Go"
        )
    assert result.metadata["interaction_status"] in ("auto_ok", "auto_partial")
    line = result.long_term_memory
    before = f"elem_1 ✅ {action} performed · validated = {result.metadata['best_locator']}"
    assert line.startswith(before) and line.endswith(" · DONE · next: elem_2"), line
    (logged,) = _logged(caplog)
    return line.removeprefix(before).removesuffix(" · DONE · next: elem_2"), logged


BOX = '<input id="b" type="checkbox" aria-label="Go"{}>'
RADIO = '<input type="radio" name="r" id="a"><input type="radio" name="r" id="b" aria-label="Go"{}>'
SHADOW = """<div id="h"></div><script>h.attachShadow({mode: 'open'}).innerHTML =
'<input id="b" type="checkbox" aria-label="Go">'</script>"""


@pytest.mark.parametrize(
    "html, action, told, logged",
    [
        # the address: host and path only
        (
            '<a id="b" href="/cart?step=2#top">Go</a>',
            "click",
            " · page moved to shop.test/cart",
            None,
        ),
        ('<a id="b" href="#x">Go</a><p id="x">x</p>', "click", "", NOT_SHOWN),
        ('<a id="b" href="?page=2">Go</a>', "click", "", NOT_SHOWN),
        (
            "<button id=\"b\" onclick=\"history.pushState(0, '', '/cart/2')\">Go</button>",
            "click",
            " · page moved to shop.test/cart/2",
            None,
        ),
        # limit: later than the settling wait
        (
            "<button id=\"b\" onclick=\"setTimeout(() => history.pushState(0, '', '/late'), 1500)\">"
            "Go</button>",
            "click",
            "",
            NOTHING,
        ),
        (
            '<form action="/paid"><input id="b" type="submit" value="Go"></form>',
            "submit",
            " · page moved to shop.test/paid",
            None,
        ),
        # the tick
        (BOX.format(""), "click", " · box now ticked", None),
        (BOX.format(" checked"), "click", " · box now unticked", None),
        (BOX.format(""), "check", " · box now ticked", None),
        (BOX.format(" checked"), "check", "", NOTHING),
        (BOX.format(" checked"), "uncheck", " · box now unticked", None),
        (
            '<input id="i" type="checkbox"><label id="b" for="i">Go</label>',
            "click",
            " · box now ticked",
            None,
        ),
        (RADIO.format(""), "click", " · box now ticked", None),
        (RADIO.format(" checked"), "click", "", NOTHING),
        (SHADOW, "click", " · box now ticked", None),
        # gone, or another one in its place, with its own click
        (BOX.format(' onclick="this.remove()"'), "click", "", NOTHING),
        (
            BOX.format(' onchange="this.outerHTML = this.outerHTML"'),
            "click",
            "",
            NOTHING,
        ),
        # a toggle button is no box, and nothing else is guessed
        ('<button id="b" aria-pressed="false">Go</button>', "click", "", NOTHING),
        ('<button id="b">Go</button>', "click", "", NOTHING),
    ],
    ids=[
        *("link", "anchor", "query-only", "app-address", "late-address", "form"),
        *("box", "box-off", "check", "check-ticked", "uncheck", "label", "radio", "radio-chosen"),
        *("shadow", "removed", "replaced", "toggle-button", "dead-button"),
    ],
)
@pytest.mark.integration
@pytest.mark.fixture
async def test_the_model_reads_a_change_that_was_seen(html, action, told, logged, caplog):
    async with shop(html + "<p>The end</p>") as page:
        assert await _step(page, caplog, action) == (told, logged or told.removeprefix(" · "))


class TestOnThePage:
    pytestmark = live

    async def test_a_box_inside_a_frame(self, caplog):
        box = '<label for="b">Go</label><input id="b" type="checkbox">'
        frame = f"<iframe id='f' srcdoc='{box}' width=400 height=200></iframe>"
        async with shop(frame) as page:
            at = 'iframe[id="f"] >>> #b'
            assert await _step(page, caplog, "check", at) == (
                " · box now ticked",
                "box now ticked",
            )

    async def test_a_choice_that_changes_the_address(self, caplog):
        html = """<select id="b" aria-label="Go"
        onchange="history.pushState(0, '', '/' + this.value)"><option>one<option>two</select>"""
        async with shop(html) as page:
            page_moved = " · page moved to shop.test/two"
            assert (await _step(page, caplog, "select", value="two"))[0] == page_moved

    async def test_a_new_tab(self, caplog):
        """browser-use's click event waits half a second for a download: the tab is there by then."""
        async with shop('<a id="b" href="/terms" target="_blank">Go</a>') as page:
            service = _service(page, "click", "#b")
            send = service._events

            def event(it):
                sent = send(it)

                async def event_result(**_):
                    await asyncio.sleep(0.5)

                sent.event_result = event_result
                return sent

            service._events = event
            with caplog.at_level(logging.INFO):
                result = await service.call("#b", element_index=5, expected_text="Go")
            assert (
                " · a new tab opened" in result.long_term_memory
            )  # the finder follows the agent there
            assert "page moved" not in result.long_term_memory
            assert _logged(caplog) == ["a new tab opened"]

    async def test_a_click_whose_event_ran_out_of_time(self, caplog):
        async with shop('<a id="b" href="/cart">Go</a>') as page:
            service = _service(page, "click", "#b")
            send = service._events

            def late(it):
                sent = send(it)

                async def event_result(**_):
                    raise TimeoutError("on_ClickElementEvent timed out after 15.0s")

                sent.event_result = event_result
                return sent

            service._events = late
            result = await service.call("#b", element_index=5, expected_text="Go")
            assert " · page moved to shop.test/cart · DONE" in result.long_term_memory

    async def test_the_second_time_the_line_is_as_before(self, caplog):
        async with shop(BOX.format("")) as page:
            service = _service(page, "click", "#b")
            with caplog.at_level(logging.INFO):
                await service.call("#b", element_index=5, expected_text="Go")
                again = await service.call("#b", element_index=5, expected_text="Go")
            assert again.long_term_memory.startswith("elem_1 ✅ already performed · validated = ")
            assert "box now" not in again.long_term_memory
            assert len(_logged(caplog)) == 1  # the first call's

    async def test_a_step_that_was_not_performed_says_what_it_said(self, caplog):
        async with shop(BOX.format(' onclick="event.preventDefault()"')) as page:
            with caplog.at_level(logging.INFO):
                result = await _service(page, "check", "#b").call(
                    "#b", element_index=5, expected_text="Go"
                )
            assert "check NOT performed" in result.long_term_memory
            assert "box now" not in result.long_term_memory and _logged(caplog) == []

    @pytest.mark.parametrize(
        "path, secret",
        [
            ("/u/s3cret-word/home", "s3cret-word"),
            ("/u/%73%33cret%2Dword", "s3cret-word"),
            ("/u/my+s3cret+word", "my s3cret word"),
        ],
    )
    async def test_a_secret_in_the_new_address_is_never_shown(self, path, secret, caplog):
        async with shop(f'<a id="b" href="{path}">Go</a>') as page:
            got = await _step(page, caplog, secrets={"PW": secret})
            assert got == ("", NOT_SHOWN)
            assert urlsplit(page.url).path == path

    async def test_a_drawn_box_stands_for_its_hidden_input(self):
        """A slider beside a hidden input, tied to it by the page's own script only."""
        html = '<input id="i" type="checkbox" hidden><b id="s" onclick="i.click()">Go</b>'
        async with shop(html) as page:
            before = await look_before(page, page.locator, "#s", "#i")
            await page.click("#s")
            assert (await seen_after(page, before, str))[0] == " · box now ticked"

    async def test_reading_moves_nothing_on_the_page(self):
        async with shop('<div style="height:3000px"></div>' + BOX.format("")) as page:
            before = await look_before(page, page.locator, "#b", None)
            await seen_after(page, before, str)
            assert before["ticked"] is False
            assert await page.evaluate("[scrollY, document.activeElement.localName]") == [0, "body"]

    async def test_a_busy_page_does_not_hold_the_step(self):
        """About a second for all reads of a step, and what was not read is not said."""
        busy = "setTimeout(() => { const end = Date.now() + 2500; while (Date.now() < end); })"
        async with shop(BOX.format("")) as page:
            before = await look_before(page, page.locator, "#b")
            await page.check("#b")
            await page.evaluate(busy)
            await asyncio.sleep(0.1)  # its script runs now
            started = time.monotonic()
            assert await seen_after(page, before, str) == ("", NOTHING)
            assert (await look_before(page, page.locator, "#b"))["ticked"] is None
            assert time.monotonic() - started < 1.5

    async def test_a_page_that_closed_itself(self):
        async with shop(BOX.format("")) as page:
            before = await look_before(page, page.locator, "#b")
            await page.close()
            assert await seen_after(page, before, str) == ("", NOTHING)


def _page(url, tabs=()):
    return SimpleNamespace(url=url, context=SimpleNamespace(pages=list(tabs)))


@pytest.mark.parametrize(
    "url, told",
    [
        ("https://a.test/x", ""),
        ("https://a.test/x?q=1#y", ""),
        ("http://a.test/x", ""),
        ("https://me:pw@a.test:8443/y;v=1?q=2#f", " · page moved to a.test:8443/y;v=1"),
        ("about:blank", ""),
        ("data:text/html,<p>hello", ""),
        ("chrome-error://chromewebdata/", ""),
        ("https://a.test/" + "z" * 200, " · page moved to a.test/" + "z" * 70 + "..."),
    ],
)
async def test_the_address_is_host_and_path_and_short(url, told):
    before = await look_before(_page("https://a.test/x"), None)
    assert (await seen_after(_page(url), before, str))[0] == told


async def test_a_box_that_never_answers_does_not_hold_the_step():
    class Stuck:
        async def element_handle(self, **_):
            return self

        async def evaluate(self, *_):
            await asyncio.sleep(5)

    page, started = _page("https://a.test/x"), time.monotonic()
    before = await look_before(page, lambda _: Stuck(), "#b")
    assert before["ticked"] is None
    assert await seen_after(page, {**before, "box": Stuck()}, str) == ("", NOTHING)
    assert time.monotonic() - started < 1.5


async def test_a_tab_that_closed_is_no_new_one():
    before = await look_before(_page("https://a.test/x", ["one", "two"]), None)
    assert await seen_after(_page("https://a.test/x", ["one"]), before, str) == ("", NOTHING)
    # one closed while another opened: the count alone would miss it
    seen = await seen_after(_page("https://a.test/x", ["one", "new"]), before, str)
    assert seen == (" · a new tab opened", "a new tab opened")


async def test_a_page_that_cannot_be_read_says_nothing():
    before = await look_before(SimpleNamespace(), None)
    assert before is None
    assert (await seen_after(SimpleNamespace(), before, str))[0] == ""
    before = await look_before(_page("https://a.test/x"), None)
    assert (await seen_after(SimpleNamespace(), before, str))[0] == ""

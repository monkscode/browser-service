"""A click that reached the page is made once and reported as performed, however slow what it opens is.

Playwright's click raises after 5 s while the site still answers, and its call log holds "performing click
action" by then. Read as "not clicked", the step sent a second and a third order, or told the agent to click
again (review of pair 4, 24 Dec 2026). The orders are counted by a real local server.

    pytest tests/test_agent/test_slow_page_click_live.py -m fixture
"""

import contextlib
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from browser_service.agent.registration import _do_interaction_playwright
from tests.test_agent.page_service import Service, open_page

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

CSS = """<!doctype html><style>*{margin:0} body{padding:40px;font:16px sans-serif}
a,button,input,p,li{display:block;height:30px;min-width:80px;margin-bottom:16px}</style>"""
GONE = "<h1>Thank you</h1><p>Order 17</p>"
FORM = '<form method="post" action="/order"><button id="b">Pay</button></form><p>x</p>'
LINK = '<a id="b" href="/order">Pay</a><p>x</p>'
SUBMIT = (
    '<form method="post" action="/order"><input type="submit" id="b" value="Pay"></form><p>x</p>'
)
LIST = """<div><button id="b" onclick="l.hidden = false">Choose</button><ul id="l" role="listbox" hidden>
<li role="option" onclick="location.href = '/order'">Blue</li></ul></div><p>x</p>"""


@contextlib.contextmanager
def shop(first, after, delay):
    """(the address of a page that shows ``first``, the orders it got): /order answers ``after`` late."""
    orders = []

    class Handler(BaseHTTPRequestHandler):
        def _serve(self):
            with contextlib.suppress(OSError):  # the browser gave up on the request
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if self.path.startswith("/order"):
                    orders.append(self.command)
                    time.sleep(delay)
                body = (CSS + (after if self.path.startswith("/order") else first)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        do_GET = do_POST = _serve

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/cart", orders
    finally:
        server.shutdown()


def _steps(action, value=""):
    return [
        {"id": "elem_1", "action": action, "description": "the Pay button", "value": value},
        {"id": "elem_2", "action": "get_text", "description": "the last line"},
    ]


def _performed(result, action):
    return result.long_term_memory.startswith(f"elem_1 ✅ {action} performed · validated = ")


@pytest.mark.parametrize(
    "first, after, delay, action",
    [
        (FORM, GONE, 7, "click"),
        (FORM, FORM, 7, "click"),
        (LINK, GONE, 7, "click"),
        (LINK, LINK, 7, "click"),
        (SUBMIT, SUBMIT, 7, "submit"),
        (FORM, GONE, 1, "click"),
    ],
    ids=["form-gone", "form-again", "link-gone", "link-again", "submit-again", "quick"],
)
async def test_a_click_that_opens_a_slow_page_orders_once(first, after, delay, action):
    with shop(first, after, delay) as (url, orders):
        async with open_page(url=url) as page:
            result = await Service(page, _steps(action)).call("#b", expected_text="Pay")
            await page.wait_for_url("**/order")
            assert len(orders) == 1
            assert _performed(result, action), result.long_term_memory


@pytest.mark.parametrize("value", ["Blue", "Blu"], ids=["exact", "partial"])
@pytest.mark.parametrize("after", [GONE, LIST], ids=["gone", "again"])
async def test_a_choice_that_opens_a_slow_page_orders_once(after, value):
    with shop(LIST, after, 7) as (url, orders):
        async with open_page(url=url) as page:
            result = await Service(page, _steps("select", value)).call("#b", expected_text="Choose")
            await page.wait_for_url("**/order")
            assert len(orders) == 1
            assert _performed(result, "select"), result.long_term_memory


@pytest.mark.parametrize("value", ["Blue", "Blu"], ids=["exact", "partial"])
async def test_the_click_to_open_tier_alone_orders_once_too(value):
    """A Tom Select or a secret reaches it without the record tier before it."""
    with shop(LIST, GONE, 7) as (url, orders):
        async with open_page(url=url) as page:
            note, status = await _do_interaction_playwright(
                page, "id=b", "select", value, "elem_1", set()
            )
            await page.wait_for_url("**/order")
            assert (len(orders), status) == (1, "auto_ok"), note


COUNT = (
    "<script>const got = []; addEventListener('click', e => got.push(e.target.id), true)</script>"
)
BUSY = "const end = Date.now() + 6500; while (Date.now() < end && got.length < 4);"


async def _click(html, locator="id=b"):
    async with open_page(CSS + COUNT + html) as page:
        page.set_default_timeout(2000)
        performed = set()
        note, status = await _do_interaction_playwright(
            page, locator, "click", "", "elem_1", performed
        )
        return note.strip(), status, performed, await page.evaluate("got")


async def test_a_click_whose_script_keeps_the_page_busy_is_made_once():
    note, status, performed, got = await _click(f'<button id="b" onclick="{BUSY}">Pay</button>')
    assert (got, status, performed) == (["b"], "auto_ok", {"elem_1"}), note


async def test_an_opener_whose_script_keeps_the_page_busy_is_clicked_once():
    """A second click would close the list again."""
    html = LIST.replace(
        "l.hidden = false",
        "l.hidden = !l.hidden; const end = Date.now() + 3500; while (Date.now() < end);",
    ).replace("location.href = '/order'", "l.hidden = true")
    for whole_step in (True, False):
        async with open_page(CSS + COUNT + html) as page:
            if whole_step:
                result = await Service(page, _steps("select", "Blue")).call(
                    "#b", expected_text="Choose"
                )
                assert _performed(result, "select"), result.long_term_memory
            else:
                note, status = await _do_interaction_playwright(
                    page, "id=b", "select", "Blue", "elem_1", set()
                )
                assert status == "auto_ok", note
            assert await page.evaluate("got") == ["b", ""]  # the opener, then the option


@pytest.mark.parametrize("value", ["Blue", "Blu"], ids=["exact", "partial"])
async def test_an_option_whose_script_keeps_the_page_busy_is_chosen_once(value):
    """The list stays open, so the next selector would find the option again."""
    busy = "const end = Date.now() + 2000; while (Date.now() < end);"
    html = LIST.replace("location.href = '/order'", busy)
    async with open_page(CSS + COUNT + html) as page:
        note, status = await _do_interaction_playwright(
            page, "id=b", "select", value, "elem_1", set()
        )
        assert await page.evaluate("got") == ["b", ""]  # the opener, then the option
        assert status == "auto_ok", note


COVER = '<div id="cover" style="position:fixed;inset:0;background:#fff8" {}></div>'


@pytest.mark.parametrize(
    "html",
    [
        '<button id="b">Pay</button>' + COVER.format(""),
        '<button id="b" onmousemove="cover.hidden = false">Pay</button>' + COVER.format("hidden"),
    ],
    ids=["covered", "covered-as-the-pointer-comes"],
)
async def test_a_click_that_a_cover_took_goes_on_to_the_next_way(html):
    """Playwright holds back a click that would land on a cover, also after its log says "performing". No forced click
    follows: the cover would hear it, and the button not."""
    note, status, _, got = await _click(html)
    assert (note, status) == ("✅ AUTO-ACTION COMPLETE: Clicked (JS)", "auto_ok")
    assert got.count("b") == 1


async def test_a_click_that_was_never_sent_still_goes_through_every_way():
    note, *_ = await _click('<button id="b" disabled>Pay</button>')
    assert note == "✅ AUTO-ACTION COMPLETE: Clicked (force)"
    note, status, performed, got = await _click("<p>x</p>")
    assert "all strategies exhausted" in note
    assert (status, performed, got) == ("auto_failed", set(), [])


async def test_a_click_event_that_ran_out_of_time_is_not_followed_by_a_second_click():
    """browser-use gives its click event 15 s: a covered button is clicked by script, which waits for the
    page's own script, so the event can end with a TimeoutError after the click."""
    async with open_page(CSS + COUNT + '<button id="b">Pay</button><p>x</p>') as page:
        service = Service(page, _steps("click"), index={1: "#b"})
        send = service._events

        def late(event):
            sent = send(event)

            async def event_result(**_):
                raise TimeoutError("on_ClickElementEvent timed out after 15.0s")

            sent.event_result = event_result
            return sent

        service._events = late
        result = await service.call("#b", expected_text="Pay", element_index=1)
        assert await page.evaluate("got") == ["b"]
        assert _performed(result, "click"), result.long_term_memory

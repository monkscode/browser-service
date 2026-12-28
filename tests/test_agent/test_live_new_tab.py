"""An element on a page our click opened in a new tab: a real browser-use session, local pages.

The finder follows the tab the agent is on, by the tab's own id. A result names its tab (``tab``, 1 = where the
first element was found) and, when a click of ours opened that tab, the element clicked (``tab_opened_by``).

    pytest tests/test_agent/test_live_new_tab.py -m live
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from browser_service.agent import element_verifier, registration
from browser_service.agent.registration import register_custom_actions

pytestmark = [pytest.mark.integration, pytest.mark.live]

STYLE = "<!doctype html><style>*{margin:0} a,button,input,p,h1,header{display:block;height:30px}</style>"
OPENS = "window.open('{}')"
PAGES = {
    "/": f"""<title>Shop</title><header id="top">Shop</header><h1 id="total">Reports</h1>
<a id="link" target="_blank" href="/report">Annual report</a><p id="end" onclick="1">First tab</p>
<button id="script" onclick="{OPENS.format("/report")}">Open report</button>
<button id="twin" onclick="{OPENS.format("/")}">Same address</button>
<button id="two" onclick="{OPENS.format("/ad")};{OPENS.format("/report")}">Two tabs</button>
<button id="slow" onclick="{OPENS.format("/slow")}">Slow report</button>
<button id="signin" onclick="{OPENS.format("/signin")}">Sign in</button>
<button id="frame" onclick="{OPENS.format("/frame")}">Framed</button>
<button id="shop" onclick="{OPENS.format("/goods")}">Goods</button>
<script>if (window.opener) document.getElementById('end').textContent = 'Second tab'</script>""",
    "/report": """<title>Report</title><header id="top">Shop</header><h1 id="total">Year 2026</h1>
<button id="more" onclick="document.getElementById('sum').textContent = 'Sum 42'">More</button><p id="sum" onclick="1">Sum 0</p>
<a id="deeper" target="_blank" href="/deep">Details</a>""",
    "/deep": "<h1 id=deep>Deep page</h1>",
    "/slow": "<h1 id=late>Late report</h1>",
    "/ad": "<h1>Buy now</h1>",
    "/signin": """<input id="user" aria-label="User name"><input id="pw" type="password" aria-label="Password">
<button id="go" onclick="window.close()">Log in</button>""",
    # a sentence spread over links, which no element owns; a card whose id a machine made
    "/goods": """<h1>Goods</h1><p id="said">Some <a href="#">tools</a> are <a href="#">very old</a> now.</p><div class="box">"""
    + "".join(
        f"<a class='card' data-test='item-01MAWAJ82{end}' href='#{words}'><b>{words}</b></a>"
        for words, end in (("Slip Joint", "NQ056C5DDQMNRMWM8"), ("Long Nose", "PEYB4XNQ3GZ2M8R7K"))
    )
    + "</div><a id='again' target='_blank' href='/goods'>Goods again</a>",
    "/frame": '<iframe id="box" width="600" height="200" srcdoc="<button id=inner>Inside</button>"></iframe>',
}


async def _serve(reader, writer):
    path = (await reader.readline()).decode().split(" ")[1]
    if path == "/slow":
        await asyncio.sleep(1.5)
    body = (STYLE + PAGES.get(path, "")).encode()
    head = f"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
    writer.write(head.encode() + body)
    await writer.drain()
    writer.close()


class Run:
    """One agent on the shop: ``find`` is its find_unique_locator call, with the number the element shows now."""

    def __init__(self, session, url):
        self.session, self.url = session, url

    def steps(self, *steps, secrets=None, verifier=None):
        elements = [
            {
                "id": f"elem_{at}",
                "action": action,
                "description": words,
                "value": value,
                "group": False,
            }
            for at, (action, words, value) in enumerate((*steps, ("click", "never", "")), start=1)
        ]
        self.agent = SimpleNamespace(tools=None, settings=None)
        assert register_custom_actions(
            self.agent, elements=elements, secrets=secrets, verifier_llm=verifier
        )
        self.words = {e["id"]: e["description"] for e in elements}
        return self

    async def find(self, element_id, dom_id, text=None, by_point=False, at=(0, 0)):
        await self.session.get_browser_state_summary()
        nodes = await self.session.get_selector_map()
        number, node = next(
            (
                (n, node)
                for n, node in nodes.items()
                if dom_id
                and dom_id in (node.attributes.get("id"), node.attributes.get("data-test"))
            ),
            (None, None),
        )
        # without a number: the point of the header (the first line of every page) or of the title below it
        blind = SimpleNamespace(x=at[0], y=at[1], width=10, height=30 if dom_id == "top" else 62)
        box = node.absolute_position if node else blind
        result = await self.agent.tools.registry.execute_action(
            "find_unique_locator",
            {
                "x": (box.x + box.width / 2) / 1920 * 1000,
                "y": (box.y + box.height / 2) / 1080 * 1000,
                "element_id": element_id,
                "element_description": self.words[element_id],
                "element_index": None if by_point else number,
                "expected_text": text,
            },
            browser_session=self.session,
        )
        return result

    async def switch(self, at):
        """The agent's own ``switch`` action, to the tab opened first (0), second (1), ..."""
        from browser_use.browser.events import SwitchTabEvent

        tab = self.tabs()[at]
        await self.session.event_bus.dispatch(SwitchTabEvent(target_id=tab))
        assert self.session.agent_focus_target_id == tab

    def tabs(self):
        return [t.target_id for t in self.session.session_manager.get_all_page_targets()]


@asynccontextmanager
async def shop(*steps, secrets=None, verifier=None):
    from browser_use.browser.session import BrowserSession

    server = await asyncio.start_server(_serve, "127.0.0.1", 0)
    url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    session = BrowserSession(
        headless=True,
        viewport={"width": 1920, "height": 1080},
        no_viewport=False,
        cross_origin_iframes=True,
        enable_default_extensions=False,
    )
    run = None
    try:
        await session.start()
        await session.navigate_to(url + "/")
        run = Run(session, url).steps(*steps, secrets=secrets, verifier=verifier)
        yield run
    finally:
        if run is not None:
            await run.agent._pw_teardown()
        await session.kill()
        server.close()


def _tab(result):
    data = result.metadata or {}
    assert data.get("found"), result.error or result.extracted_content
    return data.get("tab"), data.get("tab_opened_by")


CLICK, READ = ("click", "the opener", ""), ("get_text", "the title", "")


@pytest.mark.parametrize("by_point", [False, True])  # True: Playwright's click, not browser-use's
@pytest.mark.parametrize("opener, words", [("link", "Annual report"), ("script", "Open report")])
async def test_the_next_element_is_found_in_the_tab_the_click_opened(opener, words, by_point):
    async with shop(CLICK, READ) as run:
        clicked = await run.find("elem_1", opener, words, by_point)
        assert _tab(clicked) == (1, None)
        assert by_point or " · a new tab opened" in clicked.long_term_memory
        await run.switch(1)
        read = await run.find("elem_2", "total", "Year 2026")
        assert _tab(read) == (2, "elem_1")
        # the same address stood on the first tab with another text: two tabs are never compared
        assert "changed_by_action" not in read.metadata and "came_back" not in read.metadata


async def test_back_on_the_first_tab_and_again_on_the_second():
    steps = (
        CLICK,
        READ,
        ("get_text", "last line", ""),
        ("click", "more", ""),
        ("get_text", "sum", ""),
    )
    async with shop(*steps) as run:
        await run.find("elem_1", "link")
        await run.switch(1)
        assert _tab(await run.find("elem_2", "total", "Year 2026")) == (2, "elem_1")
        await run.switch(0)
        assert _tab(await run.find("elem_3", "end", "First tab")) == (1, None)
        await run.switch(1)
        assert _tab(await run.find("elem_4", "more", "More")) == (2, "elem_1")
        same_tab = await run.find("elem_5", "sum", "Sum 42")
        assert _tab(same_tab) == (2, "elem_1")
        assert same_tab.metadata["changed_by_action"] == "elem_4"  # one tab: compared as before


async def test_two_tabs_with_one_address_are_told_apart():
    async with shop(CLICK, READ, ("get_text", "last line", "")) as run:
        await run.find("elem_1", "twin")
        await run.switch(1)
        assert _tab(await run.find("elem_2", "end", "Second tab")) == (2, "elem_1")
        await run.switch(0)
        assert _tab(await run.find("elem_3", "end", "First tab")) == (1, None)


async def test_a_login_window_that_closes_itself():
    steps = (
        CLICK,
        ("input", "User name", "ann"),
        ("click", "Log in", ""),
        ("get_text", "last line", ""),
    )
    async with shop(*steps) as run:
        await run.find("elem_1", "signin")
        await run.switch(1)
        assert _tab(await run.find("elem_2", "user")) == (2, "elem_1")
        assert _tab(await run.find("elem_3", "go", "Log in")) == (2, "elem_1")
        for _ in range(50):
            if len(run.tabs()) == 1 and run.session.agent_focus_target_id:
                break
            await asyncio.sleep(0.1)
        assert _tab(await run.find("elem_4", "end", "First tab")) == (1, None)


async def test_a_secret_typed_in_the_new_tab_stays_hidden(caplog):
    steps = (CLICK, ("input", "Password", "{{PW}}"), ("get_text", "Password", ""))
    async with shop(*steps, secrets={"PW": "s3cret-word"}) as run:
        with caplog.at_level(logging.DEBUG):
            await run.find("elem_1", "signin")
            await run.switch(1)
            typed = await run.find("elem_2", "pw")
            read = await run.find("elem_3", "pw")
        assert _tab(typed) == (2, "elem_1")
        assert typed.metadata["interaction_status"] == "auto_ok"
        assert "s3cret-word" not in repr(typed) + repr(read) + caplog.text


async def test_a_frame_in_the_new_tab():
    async with shop(CLICK, ("click", "Inside", "")) as run:
        await run.find("elem_1", "frame")
        await run.switch(1)
        inside = await run.find("elem_2", "inner", "Inside")
        assert _tab(inside) == (2, "elem_1")
        assert ">>>" in inside.metadata["best_locator"]


async def test_what_both_tabs_show_is_found_where_the_agent_is():
    async with shop(CLICK, ("get_text", "header", "")) as run:
        await run.find("elem_1", "link")
        await run.switch(1)
        assert _tab(await run.find("elem_2", "top", "Shop")) == (2, "elem_1")


async def test_the_agent_stays_so_the_finder_stays():
    """An advert, a download, a tab nobody goes to."""
    async with shop(CLICK, READ) as run:
        await run.find("elem_1", "link")
        assert _tab(await run.find("elem_2", "total", "Reports")) == (1, None)


async def test_two_tabs_at_once_name_no_opener():
    async with shop(CLICK, READ) as run:
        clicked = await run.find("elem_1", "two")
        assert " · a new tab opened" in clicked.long_term_memory
        await run.switch(2)
        assert _tab(await run.find("elem_2", "total", "Year 2026")) == (2, None)


async def test_a_tab_the_agent_opened_itself_names_no_opener():
    from browser_use.browser.events import NavigateToUrlEvent

    async with shop(("click", "last line", ""), READ) as run:
        await run.find("elem_1", "end", "First tab")
        event = NavigateToUrlEvent(url=run.url + "/report", new_tab=True)
        await run.session.event_bus.dispatch(event)
        assert _tab(await run.find("elem_2", "total", "Year 2026")) == (2, None)


async def test_a_page_the_server_is_slow_to_send():
    """Playwright hears of the tab only once its page answers; browser-use at once."""
    async with shop(CLICK, READ) as run:
        await run.find("elem_1", "slow")
        await run.switch(1)
        await asyncio.sleep(2)
        assert _tab(await run.find("elem_2", "late", "Late report")) == (2, "elem_1")


async def test_a_tab_from_the_new_tab():
    async with shop(CLICK, ("click", "Details", ""), READ) as run:
        await run.find("elem_1", "link")
        await run.switch(1)
        assert _tab(await run.find("elem_2", "deeper", "Details")) == (2, "elem_1")
        await run.switch(2)
        assert _tab(await run.find("elem_3", "deep", "Deep page")) == (3, "elem_2")


async def test_a_second_tab_beside_an_open_one_names_no_opener():
    """The test's `Switch Page    NEW` from the first tab may take the older of the two."""
    async with shop(CLICK, ("click", "Open report", ""), READ) as run:
        await run.find("elem_1", "link")
        await run.find("elem_2", "script", "Open report")
        await run.switch(2)
        assert _tab(await run.find("elem_3", "total", "Year 2026")) == (2, None)


@pytest.fixture
def playwright_dies(monkeypatch):
    """Ends our Playwright's connection; the browser lives on, and the next call connects again."""
    browsers, choose = [], registration._agent_page

    async def noted(bs, browser, *rest):
        browsers.append(browser)
        return await choose(bs, browser, *rest)

    monkeypatch.setattr(registration, "_agent_page", noted)
    return lambda: browsers[-1].close()


async def test_a_tab_keeps_its_number_when_playwright_connects_again(playwright_dies, caplog):
    steps = (CLICK, ("get_text", "last line", ""), READ, ("click", "more", ""))
    async with shop(*steps, ("get_text", "sum", ""), ("get_text", "header", "")) as run:
        await run.find("elem_1", "link")
        await playwright_dies()  # one tab was known, two are open now
        assert _tab(await run.find("elem_2", "end", "First tab")) == (1, None)
        await run.switch(1)
        assert _tab(await run.find("elem_3", "total", "Year 2026")) == (2, "elem_1")
        assert _tab(await run.find("elem_4", "more", "More")) == (2, "elem_1")
        await playwright_dies()  # on the second tab
        read = await run.find("elem_5", "sum", "Sum 42")
        assert _tab(read) == (2, "elem_1")
        assert read.metadata["changed_by_action"] == "elem_4"  # still the tab elem_4 acted in
        await run.switch(0)
        assert _tab(await run.find("elem_6", "top", "Shop")) == (1, None)
    assert caplog.text.count("Stale Playwright connection") == 2


def _verifier(monkeypatch, *verdicts):
    """The element verifier with scripted answers; after them "match"."""
    left = list(verdicts)

    async def verify(*args):
        return element_verifier.VerifierOutcome(verdict=left.pop(0) if left else "match")

    monkeypatch.setattr(element_verifier, "verify_pick", verify)
    return object()


async def test_what_only_its_name_finds_in_the_new_tab(monkeypatch, caplog):
    """named_pick looks in the page the agent is on."""
    async with shop(CLICK, READ, verifier=_verifier(monkeypatch)) as run:
        await run.find("elem_1", "shop", "Goods")
        await run.switch(1)
        with caplog.at_level(logging.INFO):
            said = await run.find("elem_2", None, "Some tools are very old now.", at=(900, 900))
        assert _tab(said) == (2, "elem_1")
        assert said.metadata["best_locator"] == "id=said"
    assert "signal: named-pick-shipped" in caplog.text


async def test_the_second_search_in_the_new_tab():
    """The id of the card is a machine's: the click ships the words the step names it by."""
    async with shop(CLICK, ("click", "the product Long Nose", "")) as run:
        await run.find("elem_1", "shop", "Goods")
        await run.switch(1)
        card = await run.find("elem_2", "item-01MAWAJ82PEYB4XNQ3GZ2M8R7K", "Long Nose")
        assert _tab(card) == (2, "elem_1")
        assert card.metadata["best_locator"] == 'role=link[name="Long Nose"]'


async def test_a_wrong_pick_on_the_first_tab_is_no_verdict_on_the_second(monkeypatch):
    """Both tabs show the words the model names; the verifier refused the first tab's."""
    named = {"text": "Some tools are very old now.", "at": (900, 900)}
    verifier = _verifier(monkeypatch, "match", "mismatch")
    async with shop(CLICK, READ, verifier=verifier) as run:
        await run.session.navigate_to(run.url + "/goods")
        await run.find("elem_1", "again", "Goods again")
        wrong = await run.find("elem_2", None, **named)
        assert not (wrong.metadata or {}).get("found")
        await run.switch(1)
        right = await run.find("elem_2", None, **named)
        assert _tab(right) == (2, "elem_1")


async def test_a_right_pick_on_the_first_tab_is_no_verdict_on_the_second(monkeypatch):
    """Both tabs have an #total; the verifier accepted the first tab's and is asked about the second's too."""
    verifier = _verifier(monkeypatch, "match", "match", "mismatch")
    async with shop(CLICK, READ, verifier=verifier) as run:
        await run.find("elem_1", "link", "Annual report")
        first = await run.find("elem_2", "total", "Reports")
        assert first.metadata["found"] and first.metadata["tab"] == 1
        await run.switch(1)
        second = await run.find("elem_2", "total", "Year 2026")
        assert (second.metadata or {}).get("tab") != 2


async def test_a_group_is_counted_on_its_own_tab(monkeypatch):
    """The same address finds two cards on the first tab and four on the second."""
    cards = "<h1>{}</h1><div id=list>{}</div>"
    card = "<p class='card' onclick='1'>Card</p>"
    opens = f'<button id=open onclick="{OPENS.format("/four")}">Open four</button>'
    monkeypatch.setitem(PAGES, "/one", cards.format("One", card * 2) + opens)
    monkeypatch.setitem(PAGES, "/four", cards.format("Four", card * 4))
    verifier = _verifier(monkeypatch)
    words = {"id": "elem_2", "action": "get_text", "description": "the cards", "value": ""}
    async with shop(CLICK, verifier=verifier) as run:
        run.agent.tools = None
        elements = [
            {"id": "elem_1", "action": "click", "description": "Open", "value": "", "group": False},
            {**words, "group": True, "expects_count": 5},
            {
                "id": "elem_3",
                "action": "click",
                "description": "never",
                "value": "",
                "group": False,
            },
        ]
        assert register_custom_actions(run.agent, elements=elements, verifier_llm=verifier)
        run.words = {e["id"]: e["description"] for e in elements}
        await run.session.navigate_to(run.url + "/one")
        await run.find("elem_1", "open", "Open four")

        async def counted():
            await run.session.get_browser_state_summary()
            call = {"x": 10, "y": 40, "element_id": "elem_2", "element_description": "the cards"}
            result = await run.agent.tools.registry.execute_action(
                "find_unique_locator",
                {**call, "candidate_locator": ".card", "is_collection": True},
                browser_session=run.session,
            )
            return result.metadata["tab"], result.metadata["page_count"]

        assert await counted() == (1, 2)
        await run.switch(1)
        assert await counted() == (2, 4)

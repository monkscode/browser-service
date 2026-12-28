"""Does browser-use click with the mouse, or only by script? (real_click.py)

browser-use's own check runs on real pages here, over a CDP connection of its own. A red test after a browser-use
bump means: read ``DefaultActionWatchdog._check_element_occlusion`` again, then change ``real_click.py`` or delete it.
Whole runs of the service: test_live_real_click.py.
"""

import logging
import socket
from types import SimpleNamespace

import pytest
from browser_use.browser.watchdogs.default_action_watchdog import DefaultActionWatchdog
from cdp_use.client import CDPClient
from playwright.async_api import async_playwright

from browser_service.agent import real_click
from tests.test_agent.live_run import local_site

WATCHDOG = SimpleNamespace(logger=logging.getLogger(__name__))
OWN = DefaultActionWatchdog._check_element_occlusion
OWN = getattr(OWN, "__wrapped__", OWN)

BOX = "<div style='height:100px'>Top</div><button id=it style='width:200px;height:60px{style}'>{text}</button>{more}"
FRAME = "<div style='height:{top}px'>Top</div><iframe src='{src}' style='margin-left:300px;width:500px;height:300px'></iframe>{more}"
COVER = "<div style='position:fixed;inset:0;background:#fffc'>A cover</div>"
SHADOW = """<div id=host></div><script>document.getElementById('host').attachShadow({mode: '%s'}).innerHTML =
"<p>Top</p><button id=it><span>Choose</span></button>";</script>"""
LINK_LABEL = """<div id=host></div><script>document.getElementById('host').attachShadow({mode: 'open'}).innerHTML =
"<input type=checkbox id=it style='width:40px;height:40px'><label for=it style='position:absolute;left:0;top:0'>" +
"%s</label>";</script>"""
COVERING = "<%s style='display:block;width:300px;height:80px'>Terms</%s>"
PLAIN = BOX.format(style="", text="Choose", more="")
PAGES = {
    "/plain": PLAIN,
    "/under": BOX.format(style="", text="Choose", more=COVER),
    "/scrolled": "<div style='height:3000px'>Top</div>"
    + BOX.format(style="", text="Choose", more="<div style='height:3000px'></div>"),
    "/open": SHADOW % "open",
    "/closed": SHADOW % "closed",
    "/drawn": "<style>#it::before{content:'';position:absolute;inset:0}</style>"
    + BOX.format(style=";position:relative", text="Choose", more=""),
    "/label": "<style>label{position:absolute;left:0;top:0;width:300px;height:60px}</style>"
    "<input type=checkbox id=it style='width:40px;height:40px'><label for=it>Agree</label>",
    "/link-label": LINK_LABEL % (COVERING % ("a href='#terms'", "a")),
    "/text-label": LINK_LABEL % (COVERING % ("span", "span")),
    "/other-label": "<style>label{position:absolute;left:0;top:0;width:300px;height:60px}</style>"
    "<input id=it><label>A word on top</label>",
} | {
    f"/in-frame/{name}": FRAME.format(top=200, src=f"/{name}", more="")
    for name in ("plain", "under", "open", "closed", "drawn", "label", "other-label", "scrolled")
}
PAGES |= {
    "/covered-frame": FRAME.format(top=200, src="/plain", more=COVER),
    "/low-frame": FRAME.format(top=2500, src="/plain", more="<div style='height:2000px'></div>"),
    "/deep": FRAME.format(top=50, src="/in-frame/plain", more=""),
}


@pytest.fixture(autouse=True)
def own_check(monkeypatch):
    """browser-use's own function at the start of each test, whatever ran before."""
    monkeypatch.setattr(DefaultActionWatchdog, "_check_element_occlusion", OWN)
    monkeypatch.setattr(DefaultActionWatchdog, real_click._INSTALLED, False, raising=False)


async def _covered(url, between=None):
    """What browser-use's check says about the element with id ``it``, asked the way its click asks. ``between``: a
    script that runs in the last frame once, right after the browser has named the node at the point."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    async with async_playwright() as p:
        browser = await p.chromium.launch(args=[f"--remote-debugging-port={port}"])
        page = await browser.new_page(viewport={"width": 1280, "height": 800})
        await page.goto(url)
        target = await (await page.context.new_cdp_session(page)).send("Target.getTargetInfo")
        http = await page.context.request.get(f"http://127.0.0.1:{port}/json/version")
        client = CDPClient((await http.json())["webSocketDebuggerUrl"])
        await client.start()
        try:
            target_id = target["targetInfo"]["targetId"]
            attached = await client.send.Target.attachToTarget(
                params={"targetId": target_id, "flatten": True}
            )
            session = attached["sessionId"]
            await client.send.DOM.enable(session_id=session)  # as browser-use does
            tree = await client.send.DOM.getFlattenedDocument(
                params={"depth": -1, "pierce": True}, session_id=session
            )
            (node,) = [n for n in tree["nodes"] if "it" in _ids(n)]
            backend = node["backendNodeId"]
            await client.send.DOM.scrollIntoViewIfNeeded(
                params={"backendNodeId": backend}, session_id=session
            )
            quads = await client.send.DOM.getContentQuads(
                params={"backendNodeId": backend}, session_id=session
            )
            quad = quads["quads"][0]
            x, y = sum(quad[0::2]) / 4, sum(quad[1::2]) / 4
            own_session = SimpleNamespace(cdp_client=client, session_id=session)
            check = DefaultActionWatchdog._check_element_occlusion
            named, scripts = client.send.DOM.getNodeForLocation, [between] if between else []

            async def name_then_change(**params):
                hit = await named(**params)
                if scripts:
                    await page.frames[-1].evaluate(scripts.pop())
                return hit

            client.send.DOM.getNodeForLocation = name_then_change
            return await check(WATCHDOG, backend, x, y, own_session)
        finally:
            await client.stop()
            await browser.close()


def _ids(node):
    given = node.get("attributes") or []
    return [v for k, v in zip(given[0::2], given[1::2]) if k == "id"]


@pytest.mark.integration
@pytest.mark.parametrize(
    "page, by_script_before, by_script",
    [
        ("plain", False, False),
        ("scrolled", False, False),
        ("under", True, True),  # a real cover: a mouse click would land on it
        ("open", True, False),
        ("closed", True, False),
        ("drawn", False, False),
        ("label", False, False),
        ("other-label", True, True),
        ("link-label", True, True),  # a mouse click would follow the link
        ("text-label", True, False),
        ("in-frame/plain", True, False),
        ("in-frame/scrolled", True, False),
        ("in-frame/under", True, True),
        ("in-frame/open", True, False),
        ("in-frame/closed", True, False),
        ("in-frame/drawn", True, False),
        # the wrong point lands on the frame's body, which holds the element: browser-use takes that for reachable
        ("in-frame/label", False, False),
        ("in-frame/other-label", False, False),
        ("covered-frame", True, True),
        ("low-frame", True, False),
        ("deep", True, False),
    ],
)
async def test_the_mouse_is_used_where_it_reaches_the_element(page, by_script_before, by_script):
    with local_site(PAGES) as site:
        url = f"{site.url}/{page}"
        assert await _covered(url) is by_script_before
        assert real_click.click_what_is_reachable()
        assert await _covered(url) is by_script


@pytest.mark.integration
@pytest.mark.parametrize(
    "page, change",
    [
        # CI, 28 Dec 2026: "covered" by its own ::before
        ("drawn", "() => { it.style.display = 'none'; it.offsetTop; it.style.display = ''; }"),
        (
            "open",
            "() => { host.shadowRoot.querySelector('button').innerHTML = '<span>Now</span>'; }",
        ),
        ("under", "() => { document.body.lastElementChild.innerHTML = 'Still a cover'; }"),
    ],
    ids=["its-before", "its-content", "a-cover"],
)
async def test_a_page_that_is_drawn_again_while_it_is_asked(page, change):
    assert real_click.click_what_is_reachable()
    with local_site(PAGES) as site:
        assert await _covered(f"{site.url}/in-frame/{page}", change) is (page == "under")


@pytest.mark.integration
@pytest.mark.parametrize(
    "inside",
    [
        "Agree",
        "<b>Agree</b>",
        "<a>Agree</a>",
        "<a href='#terms'>Agree</a>",
        "<a href='#terms'><b>Agree</b></a>",
        "<button type=button>Agree</button>",
        "<span tabindex=0>Agree</span>",
        "<select><option>Agree</select>",
        "<details><summary>Agree</summary></details>",
    ],
)
async def test_a_label_hands_on_what_the_browser_hands_on(inside):
    """A link or a control inside the label takes the click itself; the real click says which."""
    html = f"<input type=checkbox id=it><label for=it><div id=on>{inside}</div></label>"
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page()
        await page.set_content(html)
        hit = "(el) => { const b = el.querySelector('b, a, button, span, select, summary') || el;"
        says = await page.locator("#on").evaluate(
            f"{hit} return ({real_click._HITS_JS}).call(b, document.getElementById('it')); }}"
        )
        await (
            page.locator("#on")
            .locator(
                "xpath=(.//b | .//a | .//button | .//span | .//select | .//summary | .)[last()]"
            )
            .click()
        )
        assert await page.locator("#it").is_checked() is says
        await browser.close()


def test_a_second_call_changes_nothing():
    assert real_click.click_what_is_reachable()
    once = DefaultActionWatchdog._check_element_occlusion
    assert real_click.click_what_is_reachable()
    assert DefaultActionWatchdog._check_element_occlusion is once is not OWN


def test_another_browser_use_is_left_alone(monkeypatch, caplog):
    async def newer(self, node, cdp_session):
        return False

    monkeypatch.setattr(DefaultActionWatchdog, "_check_element_occlusion", newer)
    assert real_click.click_what_is_reachable() is False
    assert DefaultActionWatchdog._check_element_occlusion is newer
    assert "(signal: frame-click-by-script)" in caplog.text


async def test_an_unreadable_page_stays_covered(monkeypatch):
    async def covered(self, backend_node_id, x, y, cdp_session):
        return True

    monkeypatch.setattr(DefaultActionWatchdog, "_check_element_occlusion", covered)
    assert real_click.click_what_is_reachable()
    check = DefaultActionWatchdog._check_element_occlusion
    assert await check(WATCHDOG, 1, 1.0, 1.0, SimpleNamespace(cdp_client=None, session_id="s"))

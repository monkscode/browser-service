"""Text under a see-through cover (plan 2026-12-23, A4), on real Chromium.

``elementFromPoint`` names the topmost element only. TodoMVC's filter list stretches over the footer, so
a point on "1 item left!" read "All Active Completed" and the read was refused every time (sweep d19). The
last source of the read gate looks deeper: the one element under the point whose own text is the text
the agent read, when that text is really drawn there and nothing above it hides it.

    pytest tests/test_locators/test_read_under_cover_live.py -m fixture
"""

import logging

import pytest

from browser_service.locators.read_target import resolve_read_address
from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = pytest.mark.integration

FOOTER = """<style>
 body{width:550px;margin:40px auto;font:14px sans-serif}
 footer{position:relative;height:20px;padding:10px 15px;text-align:center}
 .todo-count{float:left} .filters{position:absolute;left:0;right:0;margin:0;padding:0;list-style:none}
 .filters li{display:inline} button{float:right;position:relative}</style>
<ul class=todo-list><li>Buy milk</li><li>Walk the dog</li></ul>
<footer class=footer><span class=todo-count></span>
<ul class=filters><li><a href="#/">All</a></li> <li><a href="#/active">Active</a></li></ul>
<button class=clear>Clear completed</button></footer>
<script>document.querySelector('.todo-count').append('1', ' ', 'item', ' left!')</script>"""

# The real page's paper stack: the footer's ::before lies over the whole footer and draws nothing but this.
PAPER = (
    "box-shadow:0 1px 1px rgba(0,0,0,.2),0 8px 0 -3px #f6f6f6,0 9px 1px -3px rgba(0,0,0,.2),"
    "0 16px 0 -6px #f6f6f6,0 17px 2px -6px rgba(0,0,0,.2)"
)


def footer_with(css, content="''", which="before"):
    """The footer with something of its own drawn between the count and the filter list."""
    return (
        f"{FOOTER}<style>footer::{which}{{content:{content};position:absolute;right:0;bottom:0;left:0;"
        f"height:50px;overflow:hidden;{css}}}</style>"
    )


CARD = """<style>.card{position:relative;width:300px;height:160px;border:1px solid #888}
 .price{position:absolute;left:20px;top:20px;margin:0} .go{position:absolute;left:20px;bottom:10px}
 .go::after{content:'';position:absolute;%s}</style>
<div class=card><p class=price>$24.90</p><a class=go href='#'>Blue shirt</a></div>"""


def over(css="", tag="div", inner="", text="<p class=count>3 results</p>"):
    """The wanted text with one element laid over the whole page."""
    return (
        f"<style>.count{{width:120px}} .cover{{position:fixed;inset:0;width:100%;height:100%;{css}}}"
        f"</style>{text}<{tag} class=cover>{inner}</{tag}>"
    )


ON_COUNT = (45, 17)


async def _middle(page, selector):
    """The middle of the element's own text."""
    return await page.locator(selector).first.evaluate(
        """e => { const r = document.createRange(); r.selectNodeContents(e);
                  const b = r.getBoundingClientRect(); return [b.x + b.width / 2, b.y + b.height / 2]; }"""
    )


async def _read(html, text="3 results", at=".count", point=None):
    async with open_page(html) as page:
        verdict = await resolve_read_address(page, text, None, point or await _middle(page, at))
        locator = verdict.get("locator")
        return verdict, (
            await page.locator(locator).evaluate("e => e.className") if locator else None
        )


@pytest.mark.parametrize(
    "html, text, at, wanted",
    [
        (FOOTER, "1 item left!", ".todo-count", "todo-count"),
        (CARD % "inset:-200px -500px -20px -20px", "$24.90", ".price", "price"),
        # the link has a colour of its own, but it lies elsewhere: only its clear ::after is above
        (
            CARD.replace(".go{", ".go{background:#06c;")
            % "left:-20px;top:-140px;width:300px;height:180px",
            "$24.90",
            ".price",
            "price",
        ),
        (over(), "3 results", ".count", "count"),
        (over("background:#fff;opacity:0"), "3 results", ".count", "count"),
        (over("border:1px solid red"), "3 results", ".count", "count"),
        (
            over(inner="<b style='position:absolute;right:0'>Help</b>"),
            "3 results",
            ".count",
            "count",
        ),
        # nested boxes with the same text: the innermost
        (
            over(text="<div class=a><div class=b><span class=count>3 results</span></div></div>"),
            "3 results",
            ".count",
            "count",
        ),
        # the text is split over child elements
        (
            over(text="<p class=count><b>3</b> <span>results</span></p>"),
            "3 results",
            ".count span",
            "count",
        ),
    ],
    ids=[
        "todo-count",
        "stretched-link",
        "stretched-button",
        "click-shield",
        "opacity-0",
        "border",
        "text-elsewhere",
        "nested",
        "split-text",
    ],
)
async def test_the_text_under_a_see_through_cover_is_read(html, text, at, wanted, caplog):
    with caplog.at_level(logging.INFO):
        verdict, name = await _read(html, text, at)
    assert name == wanted, verdict
    assert text not in verdict["locator"]
    assert "signal: read-address-under-cover" in caplog.text


@pytest.mark.parametrize(
    "html",
    [
        over("background:#fff"),
        over("background:rgba(255,255,255,.6)"),
        over("background-image:linear-gradient(#fff,#eee)"),
        over("backdrop-filter:blur(4px)"),
        over(tag="iframe"),
        over(tag="canvas"),
        over(tag="svg", inner="<rect width=9999 height=9999 />"),
        over(tag="textarea"),
        over(inner="<p style='margin:0;padding:8px'>Sold out until Friday</p>"),
        over()
        + "<style>.cover::before{content:'';position:absolute;inset:0;background:#fff}</style>",
        over() + "<style>.cover::before{content:'In stock'}</style>",
        over() + "<style>.count{position:relative}"
        ".count::after{content:'';position:absolute;inset:0;background:#fff}</style>",
        over() + "<div style='position:fixed;inset:0;background:#fff;pointer-events:none'></div>",
        over() + "<style>body::after{content:'';position:fixed;inset:0;background:#fff;"
        "pointer-events:none}</style>",
        over() + "<style>.count{opacity:0}</style>",
        over() + "<style>.count{color:transparent}</style>",
        over() + "<style>.count{pointer-events:none}</style>",
        "<x-cover class=cover></x-cover>"
        + over()
        + "<style>x-cover{position:fixed;inset:0;z-index:9}</style><script>"
        "document.querySelector('x-cover').attachShadow({mode:'open'}).innerHTML='<p>x</p>'</script>",
    ],
    ids=[
        "white-dialog",
        "half-clear",
        "gradient",
        "blurred",
        "frame",
        "canvas",
        "svg",
        "field",
        "other-text-above",
        "before-colour",
        "before-text",
        "own-after",
        "no-pointer-above-a-clear-one",
        "no-pointer-pseudo",
        "unseen-text",
        "clear-text",
        "text-not-hit",
        "shadow-host",
    ],
)
async def test_text_that_is_not_seen_there_stays_refused(html):
    verdict, _ = await _read(html, point=ON_COUNT)
    assert "unconfirmed" in verdict


async def test_the_point_of_the_refusals_is_on_the_text():
    verdict, name = await _read(over(), point=ON_COUNT)
    assert name == "count", verdict


PANEL = (
    "<style>.panel{height:20px;overflow:hidden} .panel p{margin:60px 0 0}"
    ".row{position:absolute;top:8px;z-index:2} .row::before{content:'In stock'}</style>"
    "<div class=panel><p class=count>In stock</p></div><div class=row></div><p>Ships today</p>"
)
SCROLLED = (
    "<style>.box{height:40px;overflow:auto;width:300px} .box p{margin:0;height:40px}</style>"
    "<div class=box><p class=count>Row 1</p><p>Row 2</p><p>Row 3</p></div>"
    "<div style='position:fixed;inset:0'></div>"
)


async def test_text_that_only_the_box_holds_stays_refused():
    """The stress test's pages: CSS draws the words over a closed panel; a row scrolled out of its box."""
    async with open_page(PANEL) as page:
        assert "unconfirmed" in await resolve_read_address(page, "In stock", None, (30, 18))
    async with open_page(SCROLLED) as page:
        await page.locator(".box").evaluate("b => { b.scrollTop = 40; }")
        assert "unconfirmed" in await resolve_read_address(page, "Row 1", None, (30, 20))
        verdict = await resolve_read_address(page, "Row 2", None, (30, 20))
        assert await page.locator(verdict["locator"]).inner_text() == "Row 2"


@pytest.mark.parametrize("on_text", [True, False])
async def test_a_text_beside_its_own_link_is_read_only_on_the_text(on_text):
    """The heading's direct text is the wanted one; the point on its Edit link names the link."""
    text = (
        "<h2 class=count style='width:400px'>Orders <a href='#e' style='float:right'>Edit</a></h2>"
    )
    async with open_page(over(text=text)) as page:
        point = await _middle(page, "a")
        if on_text:
            box = await page.locator(".count").bounding_box()
            point = (box["x"] + 20, box["y"] + box["height"] / 2)
        assert ("locator" in await resolve_read_address(page, "Orders", None, point)) is on_text


async def test_a_wide_box_with_its_text_elsewhere_stays_refused():
    async with open_page(
        over(text="<div style='height:300px'><p class=count>3 results</p></div>")
    ) as p:
        assert "unconfirmed" in await resolve_read_address(p, "3 results", None, (900, 200))


@pytest.mark.parametrize(
    "css",
    ["", PAPER, "box-shadow:0 2px 4px red", "box-shadow:3px 3px 0 -1px currentcolor"],
    ids=["nothing", "the-real-page", "no-spread", "negative-spread"],
)
@pytest.mark.parametrize("which", ["before", "after"])
async def test_an_outer_shadow_hides_no_text(css, which, caplog):
    """An outer shadow is never painted inside its own box (run e2c7bf28: the count refused twice)."""
    with caplog.at_level(logging.INFO):
        verdict, name = await _read(footer_with(css, which=which), "1 item left!", ".todo-count")
    assert name == "todo-count", (verdict, caplog.text)


async def test_an_outer_shadow_of_a_veil_that_takes_no_pointer_hides_no_text(caplog):
    veil = (
        f"{FOOTER}<div class=veil></div><style>.veil{{position:fixed;inset:0;pointer-events:none}}"
        f".veil::before{{content:'';position:absolute;inset:0;{PAPER}}}</style>"
    )
    with caplog.at_level(logging.INFO):
        verdict, name = await _read(veil, "1 item left!", ".todo-count")
    assert name == "todo-count", (verdict, caplog.text)


@pytest.mark.parametrize(
    "css, content",
    [
        ("box-shadow:inset 0 0 0 99px #fff", "''"),
        (f"{PAPER},inset 0 0 0 99px #fff", "''"),
        ("box-shadow:0 0 0 9999px rgba(0,0,0,.5)", "''"),
        (f"{PAPER},0 0 0 1px #888", "''"),
        (f"{PAPER};border:1px solid red", "''"),
        (f"{PAPER};background:#fff", "''"),
        (f"{PAPER};background-image:linear-gradient(#fff,#eee)", "''"),
        (PAPER, "'In stock'"),
    ],
    ids=[
        "inset",
        "outer-and-inset",
        "positive-spread",
        "outer-and-positive-spread",
        "border",
        "colour",
        "picture",
        "text",
    ],
)
@pytest.mark.parametrize("which", ["before", "after"])
async def test_anything_else_drawn_with_the_shadow_still_hides(css, content, which, caplog):
    with caplog.at_level(logging.INFO):
        verdict, _ = await _read(footer_with(css, content, which), "1 item left!", ".todo-count")
    assert "unconfirmed" in verdict
    assert "something drawn above it may hide it" in caplog.text


@pytest.mark.parametrize("text", ["2 items left!", "All", "", "Buy milk"])
async def test_another_text_or_none_stays_refused(text):
    verdict, _ = await _read(FOOTER, text, ".todo-count")
    assert "unconfirmed" in verdict


async def test_the_same_text_elsewhere_on_the_page_does_not_matter():
    html = "<p class=twin style='position:absolute;top:600px'>3 results</p>" + over()
    verdict, name = await _read(html)
    assert name == "count", verdict


@pytest.mark.parametrize("point", [(5000, 17), (-5, -5)])
async def test_a_point_off_the_screen_reads_nothing(point):
    assert "unconfirmed" in (await _read(over(), point=point))[0]


async def test_an_uncovered_text_is_still_confirmed_by_the_first_source(caplog):
    with caplog.at_level(logging.INFO):
        verdict, name = await _read("<p class=count>3 results</p>")
    assert (name, verdict["source"]) == ("count", "screen point")
    assert "under-cover" not in caplog.text


# --- the whole call ---


async def test_the_count_is_read_in_one_call():
    """d19: 23 refused calls in the known logs, each with a point on the count and no index."""
    element = {"id": "elem_1", "action": "get_text", "description": "todo count", "group": False}
    async with open_page(FOOTER) as page:
        service = Service(page, [element])
        result = await service.call(
            await _middle(page, ".todo-count"), expected_text="1 item left!", is_collection=False
        )
        assert found(result), result
        assert "item" not in shipped(result)
        assert await page.locator(shipped(result)).inner_text() == "1 item left!"

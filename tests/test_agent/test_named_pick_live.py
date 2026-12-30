"""What the model names beats the point it guesses, through the registered action on real Chromium.

Demo rehearsal, 27 Dec 2026: eight of 49 requests ended "not found" although the model had named the right
element by its own locator or its exact words. It has no picture on its first calls, so the point lay
elsewhere. The pages below have the structure of the real ones, not their text.

    pytest tests/test_agent/test_named_pick_live.py -m fixture
"""

import html
import json
import logging
import time
from contextlib import asynccontextmanager

import pytest
import pytest_asyncio
from playwright.async_api import async_playwright

from browser_service.agent.element_verifier import VerifierOutcome
from tests.test_agent.page_service import VIEW, Service, found, shipped

pytestmark = [
    pytest.mark.integration,
    pytest.mark.fixture,
    pytest.mark.asyncio(loop_scope="module"),
]

FAR = (1500, 900)  # an empty part of the page, or of its frame


_BROWSER = []


@pytest_asyncio.fixture(scope="module", loop_scope="module", autouse=True)
async def _one_browser():
    """One browser for the file: a start for each case took most of the time."""
    async with async_playwright() as p:
        _BROWSER.append(await p.chromium.launch(headless=True))
        yield
        await _BROWSER.pop().close()


@asynccontextmanager
async def open_page(page_html=None):
    context = await _BROWSER[0].new_context(viewport=dict(zip(("width", "height"), VIEW)))
    try:
        page = await context.new_page()
        if page_html is not None:
            await page.set_content(page_html, wait_until="load")
        yield page
    finally:
        await context.close()


def _frame(inner, attrs="class='demo'", size="width:1700px;height:900px"):
    return f'<iframe {attrs} style="border:0;{size}" srcdoc="{html.escape(inner, quote=True)}"></iframe>'


def _at(page, locator):
    """The Playwright locator of an address with any number of frame hops, as the generated test reads it."""
    *frames, inner = locator.split(" >>> ")
    for frame in frames:
        page = page.frame_locator(frame)
    return page.locator(inner)


async def _ask(page, at=FAR, verdicts=("match",), index=None, secrets=None, step=None, **call):
    step = {"id": "elem_1", "action": "get_text", "description": "the message", **(step or {})}
    off = verdicts is None
    service = Service(
        page, [step, {"id": "elem_2"}], index, None if off else list(verdicts), secrets
    )
    return service, await service.call(at, **call)


async def _named(page, **call):
    """One call that has to ship: the address and the text of the one element behind it."""
    service, result = await _ask(page, **call)
    assert found(result), result.error or result.extracted_content
    best = shipped(result)
    target = _at(page, best)
    assert await target.count() == 1, best
    return best, " ".join((await target.inner_text()).split()), service


async def _nothing(page, **call):
    service, result = await _ask(page, **call)
    assert not found(result), shipped(result)
    return service, result


# --- the element named by its own locator or by its text, the point elsewhere ---

DRAG = _frame(
    "<style>div{width:120px;height:60px;border:1px solid}</style>"
    "<div id='mover'><p>Move me over there</p></div><div id='goal'><p>Leave it here</p></div>"
)


@pytest.mark.parametrize("candidate", ["id=mover", "iframe >>> #mover", "iframe.demo >>> #mover"])
async def test_a_box_in_a_frame_named_by_its_id(candidate):
    """i03: count 1 in the frame, refused: "indexed <iframe> but candidate resolves to <div>"."""
    async with open_page(f"<h1>Demo</h1>{DRAG}") as page:
        best, text, _ = await _named(
            page, candidate_locator=candidate, expected_text="Move me over there"
        )
        assert (best, text) == ("iframe.demo >>> id=mover", "Move me over there")


async def test_a_box_in_a_frame_named_by_its_text():
    async with open_page(f"<h1>Demo</h1>{DRAG}") as page:
        best, text, _ = await _named(page, expected_text="Move me over there")
        assert text == "Move me over there" and "Move" not in best


ANSWER = "<h1>Form data</h1><div class='box'>first=Mary&amp;last=Major</div><div class='box'>Received.</div>"


@pytest.mark.parametrize(
    "candidate, text",
    [("iframe >>> text=Mary", "Mary"), ("iframe >>> div", "first=Mary&last=Major"), (None, "Mary")],
)
async def test_the_answer_of_a_form_in_a_frame(candidate, text):
    """i07: part of the text by the model's locator, then the whole text 366 px off the middle of the frame."""
    async with open_page(_frame(ANSWER, "id='result'")) as page:
        best, shown, _ = await _named(page, candidate_locator=candidate, expected_text=text)
        assert best.startswith('iframe[id="result"] >>> ')
        assert shown == "first=Mary&last=Major" and "Mary" not in best


THANKS = (
    "<style>section{padding:40px}</style><section class='card'><h3>Thanks for writing, Mary Major!</h3>"
    "<p>We answer soon.</p></section><footer><h5>Quick links</h5></footer>"
)


@pytest.mark.parametrize("candidate", ["text=Thanks for writing", None])
async def test_a_message_that_stands_once_on_the_page(candidate):
    """v02: "the read locator would carry the value being read; the screen point shows 'quick links'"."""
    async with open_page(THANKS) as page:
        call = {"candidate_locator": candidate, "expected_text": "Thanks for writing, Mary Major!"}
        best, text, service = await _named(page, at="h5", **call)
        assert text == "Thanks for writing, Mary Major!" and "Mary" not in best
        assert len(service.asked) == 1


TYPED = _frame(
    "<style>input,p{display:block;width:900px;height:40px}</style><input name='first' value='Mary'>"
    "<input name='last' placeholder='Enter name' value='Major'><p>You have entered Mary Major</p>"
)


async def test_the_field_a_message_was_made_from_is_not_the_message():
    """i09: the point lay on the last field, and the field shipped as the message."""
    async with open_page(TYPED) as page:
        field = "iframe.demo >>> input[name='last']"
        _, text, _ = await _named(
            page,
            at=field,
            index={1: field, 2: "iframe"},
            element_index=1,
            verdicts=["match"],
            expected_text="You have entered Mary Major",
        )
        assert text == "You have entered Mary Major"


PANELS = _frame(
    "<style>h3{height:40px;margin:0}</style><div id='acc'>"
    + "".join(
        f"<h3 class='head' id='ui-id-{2 * i + 1}'>Part {i}</h3><div class='panel' id='ui-id-{2 * i + 2}' "
        f"style='display:{'block' if i == 3 else 'none'}'><p>Words of part {i}, quite a few.</p>"
        f"<ul><li>One</li><li>Two</li></ul></div>"
        for i in range(1, 5)
    )
    + "</div>"
)


async def test_the_open_panel_beside_the_header_under_the_point():
    """w07: the point lay on a header; the model had named the panel."""
    async with open_page(PANELS) as page:
        best, text, _ = await _named(
            page,
            at="iframe.demo >>> h3 >> nth=2",
            index={1: "iframe.demo >>> h3 >> nth=2", 2: "iframe"},
            candidate_locator="iframe.demo >>> #ui-id-8",
            expected_text="Words of part 3, quite a few. One Two",
        )
        assert (best, text) == (
            "iframe.demo >>> id=ui-id-8",
            "Words of part 3, quite a few. One Two",
        )


ARTICLE = (
    "<style>p{width:900px;line-height:24px} nav{height:300px}</style><nav><a href='#w'>Wrench</a></nav>"
    "<div id='text'><p class='empty'></p><p>A <b>wrench</b> is a generic <a href='#t'>hand tool</a> for <a "
    "href='#b'>turning bolts</a> and <a href='#n'>nuts</a>.<sup><a href='#1'>[2]</a></sup></p>"
    "<p>Another <a href='#t'>hand tool</a> is the hammer.</p>"
    "<section><h2>Past</h2><p>It is old.</p></section><section><h2>Use</h2><p>Turn it.</p></section></div>"
)


@pytest.mark.parametrize(
    "candidate",
    ["css=#text p", "#text p:not(.empty):first-of-type", None],
    ids=["all", "two-others", "none"],
)
async def test_words_spread_over_the_links_of_a_paragraph(candidate):
    """c01: no element's own text is the sentence; an inline link was taken for it."""
    words = "A wrench is a generic hand tool for turning bolts and nuts.[2]"
    async with open_page(ARTICLE) as page:
        best, text, _ = await _named(
            page, at="p a", candidate_locator=candidate, expected_text=words
        )
        assert text == words and "wrench" not in best
        assert await _at(page, best).evaluate("e => e.localName") == "p"


async def test_the_words_narrow_the_models_own_locator():
    async with open_page(ARTICLE) as page:
        call = {"candidate_locator": "xpath=//div[@id='text']//p", "expected_text": "generic hand"}
        _, text, _ = await _named(page, **call)
        assert text.startswith("A wrench")


# --- the locator and the text the model sent name different elements ---

CART = (
    "<h1>Cart</h1><p>Total <b id='total'>{total}</b></p><p><button id='save'>Save</button></p>"
    "<h2>You may also like</h2><p>Pan</p><p id='pan'>$35</p><p><button id='del'>Delete</button></p>"
)


@pytest.mark.parametrize("total, framed", [("$40", False), ("$40", True), ("$350", True)])
async def test_a_locator_that_shows_another_text_and_the_text_elsewhere(total, framed):
    """The text is of the page before: the price of a recommendation shipped as the total."""
    page_html = CART.format(total=total)
    async with open_page(_frame(page_html) if framed else page_html) as page:
        call = {"candidate_locator": "id=total", "expected_text": "$35"}
        service, result = await _nothing(page, step={"description": "the total"}, **call)
        assert service.asked == [] and "does not show your text" in result.error


async def test_a_click_on_neither_of_two_named_buttons():
    async with open_page(CART.format(total="$40")) as page:
        await page.evaluate("() => { document.onclick = (e) => { window.hit = e.target.id } }")
        step = {"action": "click", "description": "the save button"}
        await _nothing(page, candidate_locator="id=save", expected_text="Delete", step=step)
        assert await page.evaluate("window.hit || null") is None


@pytest.mark.parametrize("candidate, text", [("css=.card", "$35"), ("css=x-y", "Lid")])
async def test_a_locator_around_the_text_does_not_disagree(candidate, text):
    """Two cards, one of them reads "Pan$35Add"; an element that shows its text in a shadow root."""
    card = "<div class='card'><b>{}</b><span>${}</span><button>Add</button></div>"
    page_html = f"<h1>Shop</h1>{card.format('Pan', 35)}{card.format('Pot', 12)}<x-y></x-y>"
    async with open_page(page_html) as page:
        await page.evaluate(
            "document.querySelector('x-y').attachShadow({mode: 'open'}).innerHTML = '<p id=lid>Lid</p>'"
        )
        assert (await _named(page, candidate_locator=candidate, expected_text=text))[1] == text


# --- frames in frames ---


async def test_a_frame_in_a_frame():
    """i05: "a frame inside a frame is not supported"."""
    inner = f"Outer words {_frame('<p>Inner words</p>', '', 'width:300px;height:100px')}"
    async with open_page(_frame(inner, "id='outer'")) as page:
        best, text, service = await _named(page, expected_text="Inner words")
        assert best.startswith('iframe[id="outer"] >>> iframe >> nth=0 >>> ')
        assert text == "Inner words" and service.asked[0]["tag"] == "p"


async def _frameset(page):
    top = (
        "<frameset cols='33%,33%,33%'><frame src='/left' name='f-left'><frame src='/middle' name='f-middle'>"
        "<frame src='/right' name='f-right'></frameset>"
    )
    pages = {
        "/": "<frameset rows='50%,50%'><frame src='/top' name='f-top'><frame src='/low' name='f-low'></frameset>",
        "/top": top,
        "/left": "<body> LEFT <script>var a = 'LEFT'</script></body>",
        "/middle": "<div id='content'>MIDDLE</div>",
        "/right": "<body>RIGHT</body>",
        "/low": "<body>BOTTOM</body>",
    }

    async def serve(route):
        path = "/" + route.request.url.split("/", 3)[3]
        await route.fulfill(body=f"<html>{pages.get(path, '')}</html>", content_type="text/html")

    await page.route("http://frames.test/**", serve)
    await page.goto("http://frames.test/", wait_until="load")


@pytest.mark.parametrize(
    "call, best, text",
    [
        (
            {"candidate_locator": "id=content", "expected_text": "MIDDLE"},
            'frame[name="f-top"] >>> frame[name="f-middle"] >>> id=content',
            "MIDDLE",
        ),
        (
            {"expected_text": "LEFT"},
            'frame[name="f-top"] >>> frame[name="f-left"] >>> body',
            "LEFT",
        ),
        ({"expected_text": "BOTTOM"}, 'frame[name="f-low"] >>> body', "BOTTOM"),
    ],
)
async def test_a_frame_of_a_frameset(call, best, text):
    """i06."""
    async with open_page() as page:
        await _frameset(page)
        assert (await _named(page, at=(700, 20), **call))[:2] == (best, text)


async def test_the_number_of_a_frame_says_only_where():
    """i06, its first call: the number was the <frame>'s own."""
    async with open_page() as page:
        await _frameset(page)
        at = "frame[name='f-top']"
        best, _, _ = await _named(page, at=at, index={5: at}, element_index=5, expected_text="LEFT")
        assert best.endswith(">>> body")


PAY = "<button id='b' onclick=\"this.textContent='Paid'\">Pay</button>"


@pytest.mark.parametrize(
    "candidate, more",
    [
        ('iframe[id="preview"] >>> button', ""),  # hidden there
        ('iframe[id="gone"] >>> #b', ""),
        ('iframe[id="gone"] >>> #none', ""),  # nor by its text
    ],
    ids=["hidden-there", "no-such-frame", "no-such-frame-text"],
)
async def test_a_locator_of_one_frame_is_not_looked_for_in_another(candidate, more):
    small = "width:900px;height:300px"
    hidden = _frame(PAY.replace("<button", "<button hidden"), "id='preview'", small)
    async with open_page(hidden + _frame(PAY + more, "id='sponsor'", small)) as page:
        step = {"action": "click", "description": "the pay button of the preview"}
        service, result = await _nothing(
            page, candidate_locator=candidate, expected_text="Pay", step=step
        )
        assert service.asked == []
        assert ("no frame of the page is the one" in result.error) is ("gone" in candidate)
        assert await page.frame_locator("#sponsor").locator("#b").inner_text() == "Pay"


@pytest.mark.parametrize("hops", ['iframe[name="in"]', "#out >>> iframe", "#out", "iframe"])
async def test_the_named_frame_and_the_frames_in_it(hops):
    """The model may name the inner frame alone, or the outer one alone."""
    inner = _frame("<p id='m'>Saved</p>", "name='in'", "width:300px;height:100px")
    async with open_page(f"<p id='m'>Saved</p>{_frame(inner, 'id=out')}") as page:
        best, _, service = await _named(
            page, candidate_locator=f"{hops} >>> #m", expected_text="Saved"
        )
        assert best == 'iframe[id="out"] >>> iframe[name="in"] >>> id=m'
        assert service.asked[0]["in_frame"] == 'iframe[id="out"] >>> iframe[name="in"]'


# --- a performed step ---

FORM = (
    "<body style='height:900px'><h1>Pay</h1><button id='pay' onclick=\"this.textContent='Paid'\">Pay now</button>"
    "<div id='note'>Nothing paid</div></body>"
)


@pytest.mark.parametrize("deep", [False, True], ids=["frame", "frame-in-frame"])
async def test_a_click_acts_on_the_named_button(deep):
    page_html = _frame(FORM, "id='app'")
    if deep:
        page_html = _frame(page_html, "id='shell'", "width:1800px;height:950px")
    async with open_page(page_html) as page:
        step = {"action": "click", "description": "the pay button"}
        call = {"candidate_locator": "id=pay", "expected_text": "Pay now", "step": step}
        service, result = await _ask(page, **call)
        assert found(result), result.error
        assert shipped(result).startswith(
            'iframe[id="shell"] >>> ' * deep + 'iframe[id="app"] >>> '
        )
        assert (result.metadata or {})["interaction_status"] == "auto_ok"
        app = page.frames[-1]
        assert await app.locator("#pay").inner_text() == "Paid"
        assert len(service.asked) == 1


async def test_a_field_is_typed_in():
    form = "<h1>Search</h1><label>Word <input id='q' placeholder='A word'></label>"
    async with open_page(_frame(_frame(form, "name='in'"), "id='out'")) as page:
        step = {"action": "input", "value": "bolts", "description": "the search field"}
        call = {"candidate_locator": "#q", "expected_text": "A word", "step": step}
        _, result = await _ask(page, **call)
        assert shipped(result) == 'iframe[id="out"] >>> iframe[name="in"] >>> #q'
        assert await page.frames[-1].locator("#q").input_value() == "bolts"


@pytest.mark.parametrize("action", ["input", "check", "upload"])
async def test_an_element_that_cannot_do_the_step_is_nothing(action):
    async with open_page(FORM) as page:
        step = {"action": action, "value": "x", "description": "the note"}
        await _nothing(page, candidate_locator="id=note", expected_text="Nothing paid", step=step)


# --- a group named by one of its members ---


def _cards(names, tail=""):
    cards = "".join(
        f"""<div class="col-4"><div class="wrap"><div class="info"><img src="/{i}" alt="shop goods" width=80
        height=80><h2>{i}00</h2><p>{n}</p><a class="add" data-id="{i}">Add</a></div><div class="over"><div><h2>{i}00</h2>
        <p>{n}</p><a class="add" data-id="{i}">Add</a></div></div></div></div>"""
        for i, n in enumerate(names, 1)
    )
    return (
        "<style>.wrap{overflow:hidden;position:relative} .over{position:absolute;top:0;height:0;width:100%}"
        ".over div{position:absolute;bottom:0} .col-4{float:left;width:300px} .side{height:200px}</style>"
        f"<div class='side'><p>Menu</p></div><div class='goods'><h2>All goods</h2>{cards}{tail}</div>"
    )


GOODS = ["Red Kettle", "Blue Kettle", "Pan"]
NAMES = {"group": True, "description": "name of each article in the results"}
ONE = "//div[contains(@class, 'info')]//p[text()='Red Kettle']"


@pytest.mark.parametrize("candidate", [ONE, None])
@pytest.mark.parametrize("flag", [None, False, True])
async def test_the_group_of_the_named_member(candidate, flag):
    """s06: the candidate is one real member of the group, no number was sent."""
    async with open_page(_cards(GOODS)) as page:
        call = {
            "expected_text": "Red Kettle",
            "candidate_locator": candidate,
            "is_collection": flag,
        }
        service, result = await _ask(page, step=NAMES, **call)
        assert found(result), result.error
        assert await _at(page, shipped(result)).all_inner_texts() == GOODS
        assert result.metadata["element_type"] == "collection" and result.metadata["count"] == 3
        assert set(service.asked[0]) == {"first", "middle", "last"} and len(service.asked) == 1


async def test_a_member_wrapped_by_an_advert():
    """s06 on some days: a script of the page puts the name of one card into a link of its own."""
    wrapped = _cards(GOODS).replace(
        "<p>Red Kettle", "<p><a class='ad'><span>Red Kettle</span></a>", 1
    )
    async with open_page(wrapped) as page:
        _, result = await _ask(page, step=NAMES, expected_text="Red Kettle")
        assert await _at(page, shipped(result)).all_inner_texts() == GOODS


@pytest.mark.parametrize(
    "page_html, verdicts",
    [
        (_cards(GOODS), ["mismatch"]),
        (_cards(GOODS[:1]), ["match"]),  # never one item for a group
        (_cards([*GOODS, "Red Kettle"]), ["match"]),  # two of them
        (_cards(GOODS, "<div class='col-4'><p>Advert</p></div>"), ["match"]),  # a card without one
    ],
    ids=["mismatch", "one-card", "two-members", "another-card"],
)
async def test_no_group(page_html, verdicts):
    async with open_page(page_html) as page:
        await _nothing(page, step=NAMES, verdicts=verdicts, expected_text="Red Kettle")


async def test_a_second_list_with_the_same_cards_is_not_the_group():
    """The count and "every item" would run over the recommendations too."""
    more = _cards(["Hat", "Shoe"]).split("<h2>All goods</h2>")[1]
    both = f"{_cards(GOODS)}<div class='goods'><h2>Recommended</h2>{more}"
    async with open_page(both) as page:
        await _nothing(page, step=NAMES, expected_text="Red Kettle")


async def test_a_group_address_that_robot_would_change():
    async with open_page(_cards(GOODS).replace('"col-4"', '"${kind}"')) as page:
        await _nothing(page, step=NAMES, expected_text="Red Kettle")


async def test_the_size_of_a_group_is_not_told(monkeypatch):
    async def verdict(*_):
        return VerifierOutcome("mismatch", reason="3 names of 12 results")

    monkeypatch.setattr(Service, "_verdict", verdict)
    async with open_page(_cards(GOODS)) as page:
        _, result = await _nothing(page, step=NAMES, expected_text="Red Kettle")
        assert "(# names of # results)" in result.error


# --- nothing ships but on the verifier's word ---


@pytest.mark.parametrize(
    "verdicts", [None, ["mismatch"], ["unsure"], ["skipped", "skipped"]], ids=str
)
async def test_only_a_match_ships(verdicts):
    async with open_page(THANKS) as page:
        service, result = await _nothing(
            page, at="h5", verdicts=verdicts, expected_text="Thanks for writing, Mary Major!"
        )
        assert len(service.asked) == (0 if verdicts is None else len(verdicts))
        told = result.error or result.extracted_content
        assert ("not the one the step means" in told) == (verdicts == ["mismatch"])


async def test_a_judged_element_is_not_asked_about_again():
    async with open_page(THANKS) as page:
        words = "Thanks for writing, Mary Major!"
        call = {"candidate_locator": "css=section h3", "expected_text": words}
        service, _ = await _nothing(page, at="h5", verdicts=["mismatch"], **call)
        again = await service.call("h5", expected_text=words)  # another address, the same element
        assert not found(again) and len(service.asked) == 1


async def test_a_silent_verifier_is_asked_once_more():
    async with open_page(THANKS) as page:
        service, result = await _ask(
            page,
            at="h5",
            verdicts=["skipped", "match"],
            expected_text="Thanks for writing, Mary Major!",
        )
        assert found(result) and len(service.asked) == 2


@pytest.mark.parametrize(
    "call",
    [
        {"index": {5: "h5"}, "at": "h5", "element_index": 5},
        {"row_anchor_text": "Mary"},
        {"description": "the message in the row containing 'Mary'"},
        {"candidate_locator": "text=Thanks", "expected_text": None},
    ],
    ids=["own-number", "row", "row-in-words", "no-evidence"],
)
async def test_a_miss_with_its_own_reason_stays(call):
    async with open_page(THANKS) as page:
        call = {"expected_text": "Thanks for writing, Mary Major!", "at": (900, 700), **call}
        service, _ = await _nothing(page, **call)
        assert service.asked == []


# --- exactly one visible element, over all documents ---

TWICE = "<p>Saved</p><div id='b'><p>Saved</p></div>"


@pytest.mark.parametrize(
    "page_html, count",
    [
        (TWICE, 2),
        (f"<p>Saved</p>{_frame('<p>Saved</p>')}", 2),
        (_frame("<p>Saved</p>", "class='a'") + _frame("<p>Saved</p>", "class='b'"), 2),
        ("<p>Saved to disk</p><p>Not saved yet</p>", 2),
    ],
    ids=["page", "page-and-frame", "two-frames", "as-a-part"],
)
async def test_two_visible_elements_are_none(page_html, count):
    async with open_page(page_html) as page:
        service, result = await _nothing(page, expected_text="Saved")
        assert service.asked == [] and f"{count} visible elements show your text" in result.error


@pytest.mark.parametrize(
    "twin",
    [
        "<p style='display:none'>Saved</p>",
        "<p style='visibility:hidden'>Saved</p>",
        "<p style='opacity:0'>Saved</p>",
        "<div style='height:0;overflow:hidden'><p>Saved</p></div>",
        "<div style='overflow:hidden;width:90px;white-space:nowrap'>Now <p style='margin-left:200px'>Saved</p></div>",
        "<p style='position:absolute;left:-9999px'>Saved</p>",
        "<p style='position:absolute;width:1px;height:1px;overflow:hidden'>Saved</p>",
        "<script>var state = 'Saved'</script>",
        "<select><option>New</option><option>Saved</option></select>",
        "<span title='Saved'>i</span>",
        "<svg width=20 height=20><title>Saved</title><path d='M0 0h9v9z'/></svg>",
        _frame("<p>Saved</p>", "style='display:none'", "display:none"),
        _frame("<p>Saved</p>", "", "width:0;height:0"),
    ],
    ids="display visibility opacity folded next-slide off-page screen-reader script option tooltip svg-title "
    "hidden-frame empty-frame".split(),
)
async def test_a_twin_nobody_sees_does_not_count(twin):
    async with open_page(f"<h1>Files</h1><p id='state'>Saved</p><aside>{twin}</aside>") as page:
        best, _, _ = await _named(page, expected_text="Saved")
        assert best == "id=state"


@pytest.mark.parametrize(
    "around",
    ["overflow:auto;height:50px", "overflow:hidden;height:20px;position:static"],
    ids=["scrolled-out", "cuts-nothing"],
)
async def test_a_twin_that_can_be_seen_counts(around):
    inner = "<div style='height:200px'></div><p>Saved</p>"
    if "hidden" in around:
        inner = "<p style='position:absolute;top:300px'>Saved</p>"
    async with open_page(f"<h1>Files</h1><p>Saved</p><div style='{around}'>{inner}</div>") as page:
        await _nothing(page, expected_text="Saved")


SCROLLED = "<div style='height:200px'></div><p>Saved</p>"


@pytest.mark.parametrize(
    "box",
    [
        f"<div style='overflow:hidden auto;height:50px'>{SCROLLED}</div>",
        f"<div style='overflow:hidden;height:50px'><div style='overflow:auto;height:50px'>{SCROLLED}</div></div>",
    ],
    ids=["one-axis", "in-a-cut-box"],
)
async def test_what_one_can_scroll_to_is_seen(box):
    """Side bars and app shells cut one axis, or sit in a box that cuts."""
    async with open_page(f"<h1>Files</h1>{box}") as page:
        assert (await _named(page, expected_text="Saved"))[1] == "Saved"
        await page.evaluate("document.body.append(document.querySelector('p').cloneNode(true))")
        _, result = await _nothing(page, expected_text="Saved")
        assert "2 visible elements" in result.error


@pytest.mark.parametrize(
    "price, twin",
    [
        ("<span>$35</span><button>Add</button>", "<p>$35</p>"),
        ("$35<button>Add</button>", "<p>From $35</p>"),
    ],
    ids=["an-element", "its-own-words"],
)
async def test_a_text_that_runs_into_the_next_element(price, twin):
    """The page reads "$35Add" there: no whole word, and the twin counted as the only one."""
    async with open_page(f"<h1>Pan</h1><div>{price}</div>") as page:
        assert (await _named(page, expected_text="$35"))[1].startswith("$35")
        await page.evaluate("(t) => document.body.insertAdjacentHTML('beforeend', t)", twin)
        _, result = await _nothing(page, expected_text="$35")
        assert "2 visible elements" in result.error


@pytest.mark.parametrize("word", ["20", "OK"])
async def test_a_very_short_text_counts_only_as_a_whole(word):
    async with open_page(f"<p>{word} of 55 shown</p>") as page:
        await _nothing(page, expected_text=word)
    async with open_page(f"<p>{word} of 55 shown</p><b id='n'>{word}</b>") as page:
        assert (await _named(page, expected_text=word))[0] == "id=n"


@pytest.mark.parametrize(
    "said, yes",
    [
        ("Order 12 was", True),
        ("order 12  WAS sent", True),
        ("Order 12 was se...", True),
        ("rder 12 was", False),
        ("Order 1", False),
        ("Order (12) [was", False),
    ],
)
async def test_whole_words(said, yes):
    async with open_page("<p id='o'>Order 12 was sent.</p><p>Bye</p>") as page:
        _, result = await _ask(page, expected_text=said)
        assert found(result) is yes


async def test_a_text_the_step_before_changed_ships_nothing():
    """The model's words are of the page before; its locator finds an element that says something else."""
    async with open_page("<p id='state'>Saved</p><p>Bye</p>") as page:
        service, _ = await _nothing(page, candidate_locator="id=state", expected_text="Saving now")
        assert service.asked == []


# --- shadow roots, frames without an answer, secrets ---


@pytest.mark.parametrize("mode, count", [("open", 2), ("closed", 0)])
async def test_a_shadow_root(mode, count):
    make = (
        f"document.querySelector('x-y').attachShadow({{mode:'{mode}'}}).innerHTML = '<p>Saved</p>'"
    )
    async with open_page("<x-y></x-y><p>Bye</p>") as page:
        await page.evaluate(make)
        if count:  # it stands once, and its address finds that one, not the host around it
            best, text, _ = await _named(page, expected_text="Saved")
            assert text == "Saved" and await page.locator(best).evaluate("e => e.localName") == "p"
        else:
            service, _ = await _nothing(page, expected_text="Saved")
            assert service.asked == []
        await page.evaluate(
            "document.body.append(Object.assign(document.createElement('p'), {id: 's', textContent: 'Saved'}))"
        )
        _, result = await _ask(page, expected_text="Saved")
        assert found(result) is (count == 0)


async def test_thirty_adverts_and_a_frame_that_never_answers():
    adverts = "".join(
        f"<iframe src='http://ads.test/{i}' width=200 height=60></iframe>" for i in range(30)
    )
    dead = "<iframe src='http://dead.test/' width=200 height=60></iframe>"

    async def serve(route):
        await route.fulfill(body=f"<p>Buy {route.request.url[-2:]}</p>", content_type="text/html")

    async with open_page() as page:
        await page.route("http://ads.test/**", serve)
        await page.route("http://dead.test/**", lambda route: None)
        await page.route(
            "http://shop.test/",
            lambda route: route.fulfill(
                body=f"<p id='state'>Saved</p>{adverts}{dead}", content_type="text/html"
            ),
        )
        await page.goto("http://shop.test/", wait_until="commit")
        await page.wait_for_function("document.querySelectorAll('iframe').length === 31")
        start = time.monotonic()
        best, _, _ = await _named(page, expected_text="Saved")
        assert best == "id=state" and time.monotonic() - start < 20


@pytest.mark.parametrize("moves", [False, True])
@pytest.mark.parametrize("action", ["get_text", "click"])
async def test_the_element_judged_is_the_one_that_ships(action, moves):
    """The cards change places while the verifier thinks: a read's place then leads to another card, a click goes by
    the words, which still lead to the same one."""
    cards = "".join(f"<li><b>{name}</b><i>new</i></li>" for name in ("Lamp", "Chair", "Desk"))
    async with open_page(f"<h1>Shop</h1><ul>{cards}</ul>") as page:
        step = {"id": "elem_1", "action": action, "description": "the second card's name"}
        service = Service(page, [step, {"id": "elem_2"}], verdicts=["match"])
        answer = service._verdict

        async def slow(*args):
            if moves:
                await page.evaluate(
                    "() => { const u = document.querySelector('ul'); u.append(u.firstElementChild); }"
                )
            return await answer(*args)

        service._verdict = slow
        result = await service.call(FAR, expected_text="Chair")
        assert len(service.asked) == 1
        assert found(result) is (action == "click" or not moves), shipped(result)
        if found(result):
            assert "Chair" in await _at(page, shipped(result)).inner_text()
        else:
            assert "the page changed while it was judged" in result.error


@pytest.mark.parametrize("action", ["get_text", "click"])
async def test_a_list_written_anew_with_the_same_words_is_the_same_list(action):
    cards = "".join(f"<li><b>{name}</b><i>new</i></li>" for name in ("Lamp", "Chair", "Desk"))
    async with open_page(f"<h1>Shop</h1><ul>{cards}</ul>") as page:
        step = {"id": "elem_1", "action": action, "description": "the second card's name"}
        service = Service(page, [step, {"id": "elem_2"}], verdicts=["match"])
        answer = service._verdict

        async def slow(*args):
            await page.evaluate(
                "() => { const u = document.querySelector('ul'); u.innerHTML = u.innerHTML; }"
            )
            return await answer(*args)

        service._verdict = slow
        result = await service.call(FAR, expected_text="Chair")
        assert found(result)
        assert "Chair" in await _at(page, shipped(result)).inner_text()


SECRET = "hunter2-very-secret"


CLICK = {"action": "click", "description": "go on"}
GO = {"candidate_locator": "id=go", "expected_text": "Continue", "step": CLICK}


@pytest.mark.parametrize(
    "page_html, call",
    [
        (f"<p id='w'>Welcome {SECRET}</p><p>Bye</p>", {"expected_text": f"Welcome {SECRET}"}),
        (f"<p id='w'>Welcome {SECRET}</p><p>Bye</p>", {"expected_text": "Welcome"}),
        (f"<p id='w'>Hi</p><i id='{SECRET}'>Bye</i>", {"expected_text": "Bye"}),
        (f"<h1>x</h1><button id='go'>Continue as {SECRET}</button>", GO),
        (f"<h1>x</h1><button id='go' name='{SECRET}'>Continue</button>", GO),
        (f"<h1>x</h1><button id='go' data-user='{SECRET}'>Continue</button>", GO),
        (f"<h1>x</h1><div class='{SECRET}'><button id='go'>Continue</button></div>", GO),
        (_frame("<button id='go'>Continue</button>", f"id='{SECRET}'"), {**GO, "at": (1900, 1000)}),
    ],
    ids=[
        "sent",
        "beside",
        "id",
        "click-text",
        "click-name",
        "click-data",
        "click-parent",
        "click-frame",
    ],
)
async def test_an_org_secret_never_leaves(page_html, call, caplog):
    """This step gives it to no logger of any module, for a read and for a performed step. What the model
    itself sent is in the log before, with the verifier off (this step does not run then) as well."""
    names = []
    async with open_page(page_html) as page:
        caplog.set_level(logging.DEBUG)
        for verdicts in (None, ["match"]):
            caplog.clear()
            service, result = await _nothing(
                page, secrets={"PW": SECRET}, verdicts=verdicts, **call
            )
            names.append([r.name for r in caplog.records if SECRET in r.getMessage()])
        assert names[1] == names[0]
        assert names[1] == [] or SECRET in call["expected_text"]
        assert SECRET not in json.dumps(service.asked) and SECRET not in (result.error or "")

"""A list the step means, sent with its first item's text, through the registered action on real Chromium.

Runs of 28 Dec 2026 (gov.uk, python.org): the model sent the list's own address (count 1) and the first result's
title. The word check set the address aside, the finder picked the title's link, the element verifier refused that,
twice: NOT FOUND. In three more runs (one of 29 Dec, d152d5bd) the verifier called the link a match, and it shipped for
the list. The pages below have the structure of the real ones, not their text.

    pytest tests/test_agent/test_list_named_by_first_item_live.py -m fixture
"""

import html
from functools import partial

import pytest

from tests.test_agent import page_service
from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture, pytest.mark.asyncio]

MORE = "How to apply, how long it takes, how much it costs and what to do when it was lost. " * 4
GOV = (
    "<main id='content'><div class='finder'><form><h2>Filter and sort</h2><p>6,350 results</p></form>"
    "<div id='js-results'><div class='finder-results' data-module='track'><ul class='doc-list'>"
    + "".join(
        f"<li class='doc-list__item'><div><a href='#{n}'>{title}</a></div><p>{MORE}</p></li>"
        for n, title in enumerate(
            ["Renew your old pass", "Get your first pass", "Report a lost pass"]
        )
    )
    + "</ul></div></div></div></main>"
)
PYTHON = (
    "<section class='main-content'><form action='/search'><h3>Results</h3><ul class='list-recent-events menu'>"
    + "".join(
        f"<li><h3><a href='#{n}'>{title}</a></h3><p>{MORE}</p></li>"
        for n, title in enumerate(["Highlights: Old 2.4", "PEP 318", "Glossary"])
    )
    + "</ul></form></section>"
)
LIST = {
    "id": "elem_1",
    "action": "get_text",
    "locate_only": True,
    "description": "search results list in the main content area",
}
OTHER = {"id": "elem_2"}
GOV_CALL = {
    "expected_text": "Renew your old pass",
    "candidate_locator": ".finder-results, ul.gem-list, [data-module='finder-results']",
}
FAR = (1500, 900)


async def _is(page, locator, selector):
    """``locator`` finds exactly the one element ``selector`` finds."""
    target = await page.locator(selector).element_handle()
    return await page.locator(locator).evaluate_all(
        "(els, t) => els.length === 1 && els[0] === t", target
    )


@pytest.mark.parametrize(
    "page_html, call, want",
    [
        (GOV, GOV_CALL, ".finder-results"),
        (GOV, {**GOV_CALL, "candidate_locator": "ul.doc-list"}, "ul.doc-list"),
        (
            PYTHON,
            {
                "expected_text": "Highlights: Old 2.4",
                "candidate_locator": "css=ul.list-recent-events.menu",
            },
            "ul.menu",
        ),
    ],
    ids=["gov-wrapper", "gov-list", "python"],
)
async def test_the_list_ships_when_the_verifier_says_so(page_html, call, want):
    async with open_page(page_html) as page:
        service = Service(page, [LIST, OTHER], verdicts=["mismatch", "match"])
        result = await service.call(FAR, **call)
        assert found(result), result.error
        assert await _is(page, shipped(result), want), shipped(result)
        assert call["expected_text"] not in shipped(result)
        assert len(service.asked) == 2 and service.asked[0]["tag"] == "a"
        assert result.metadata["count"] == 1 and result.metadata.get("element_type") != "link"
        assert not {"candidate_text_refused", "named_match"} & set(result.metadata)


async def test_the_number_of_the_container_too():
    """9906b4d7, second try: the number and the address both name the container."""
    async with open_page(GOV) as page:
        service = Service(page, [LIST, OTHER], {7: "#js-results"}, ["mismatch", "match"])
        result = await service.call(
            "#js-results",
            element_index=7,
            expected_text="Renew your old pass",
            candidate_locator="id=js-results",
        )
        assert shipped(result) == "id=js-results", result.error


async def test_a_list_in_a_frame():
    frame = (
        "<iframe id='shop' style='width:1700px;height:900px' "
        f'srcdoc="{html.escape(PYTHON, quote=True)}"></iframe>'
    )
    async with open_page(frame) as page:
        await page.frame_locator("#shop").locator("ul.menu").wait_for()
        service = Service(page, [LIST, OTHER], {3: "iframe"}, ["mismatch", "match"])
        result = await service.call(
            (800, 400), expected_text="Highlights: Old 2.4", candidate_locator="ul.menu"
        )
        assert found(result), result.error
        outer, _, inner = shipped(result).partition(" >>> ")
        assert "shop" in outer
        assert await page.frame_locator("#shop").locator(inner).evaluate("e => e.localName") == "ul"


# --- the other direction ---


@pytest.mark.parametrize("style", ["display:contents", ""], ids=["contents", "floated"])
async def test_only_the_address_is_asked_about_never_what_shows_the_text(style):
    """The list is not visible by itself: the innermost element with the text is the refused title again."""
    items = "".join(
        f"<li class='it' style='float:left;width:300px'><div><a href='#{n}'><span class='t'>{title}</span></a></div>"
        f"<p>{MORE}</p></li>"
        for n, title in enumerate(
            ["Renew your old pass", "Get your first pass", "Report a lost pass"]
        )
    )
    async with open_page(
        f"<main><h1>Find</h1><ul class='res' style='{style}'>{items}</ul></main>"
    ) as page:
        service = Service(page, [LIST, OTHER], verdicts=["mismatch", "match"])
        result = await service.call(
            FAR, expected_text="Renew your old pass", candidate_locator="ul.res"
        )
        assert not found(result), shipped(result)
        assert len(service.asked) == 1


@pytest.mark.parametrize("second", ["mismatch", "unsure", "skipped"])
async def test_only_a_match_ships_and_two_refusals_are_the_end(second):
    async with open_page(GOV) as page:
        answers = [second] * (2 if second == "skipped" else 1)
        service = Service(
            page, [LIST, OTHER], verdicts=["mismatch", *answers, "mismatch", *answers]
        )
        first = await service.call(FAR, **GOV_CALL)
        assert not found(first) and "call find_unique_locator again" in first.error
        last = await service.call(FAR, **GOV_CALL)
        assert not found(last) and "NOT FOUND" in last.extracted_content
        # a container judged a different element is not asked about twice
        links = [facts for facts in service.asked if facts["tag"] == "a"]
        assert len(links) == 2
        if second == "mismatch":
            assert len(service.asked) == 3


# over 500 characters: a shorter card passes the word check, as before
CARD = (
    "<div class='card'><h3>Blue shoes</h3><p class='was'>Was $49</p><p class='now'>Now $35</p>"
    f"<p>{MORE * 2}</p><button>Add</button></div><div class='card2'><p>Red shoes</p></div>"
)
CARD_CALL = {"expected_text": "Now $35", "candidate_locator": "div.card"}


async def test_a_value_step_never_gets_the_card():
    """The step reads a value: the card is not even asked about."""
    step = {"id": "elem_1", "action": "get_text", "description": "the price of the blue shoes"}
    async with open_page(CARD) as page:
        service = Service(page, [step, OTHER], verdicts=["mismatch", "match"])
        result = await service.call("p.now", **CARD_CALL)
        assert not found(result), shipped(result)
        assert [facts["tag"] for facts in service.asked] == ["p"]


async def test_a_card_that_the_verifier_refuses_does_not_ship():
    """The step only waits for the price, so the card is asked about: the verifier's no stands."""
    step = {**LIST, "description": "the price of the blue shoes"}
    async with open_page(CARD) as page:
        service = Service(page, [step, OTHER], verdicts=["mismatch"] * 3)
        for _ in range(2):
            result = await service.call("p.now", **CARD_CALL)
            assert not found(result), shipped(result)
        assert [facts["tag"] for facts in service.asked] == ["p", "div", "p"]
        assert "NOT FOUND" in result.extracted_content


@pytest.mark.parametrize(
    "extra_step, call, index",
    [
        ({"group": True}, {"is_collection": True}, None),
        ({}, {"row_anchor_text": "Renew your old pass"}, None),
        # CANDIDATE IDENTITY REJECT: the number names another element than the address
        ({}, {"element_index": 5, "at": "form h2"}, {5: "form h2"}),
        # the address does not show the text sent
        ({}, {"candidate_locator": "form"}, None),
    ],
    ids=["group", "row", "another-number", "another-text"],
)
async def test_the_other_guards_keep_their_say(extra_step, call, index):
    async with open_page(GOV) as page:
        service = Service(page, [{**LIST, **extra_step}, OTHER], index, ["mismatch", "match"])
        call = {**GOV_CALL, "candidate_locator": "ul.doc-list", **call}
        result = await service.call(call.pop("at", FAR), **call)
        for box in ("ul.doc-list", "form"):
            assert not found(result) or not await _is(page, shipped(result), box)


# --- the verifier takes the first item for the list ---

ROWS = "".join(
    f"<tr><td>{name}</td><td>Sales</td><td>{MORE}</td></tr>"
    for name in ("Ann Low", "Bo Hay", "Cy Dun")
)
TABLE = (
    "<main><h1>Staff</h1><table id='staff'><thead><tr><th>Name</th><th>Team</th><th>Notes</th></tr></thead>"
    f"<tbody>{ROWS}</tbody></table></main>"
)
TABLE_CALL = {"expected_text": "Ann Low", "candidate_locator": "id=staff"}
PYTHON_CALL = {"expected_text": "Highlights: Old 2.4", "candidate_locator": "css=ul.menu"}


@pytest.mark.parametrize("first", ["match", "unsure"])
@pytest.mark.parametrize(
    "page_html, call, want",
    [
        (GOV, GOV_CALL, ".finder-results"),
        (GOV, {**GOV_CALL, "candidate_locator": "ul.doc-list"}, "ul.doc-list"),
        (PYTHON, PYTHON_CALL, "ul.menu"),
        (PYTHON, {**PYTHON_CALL, "expected_text": "PEP 318"}, "ul.menu"),
        (TABLE, TABLE_CALL, "#staff"),
    ],
    ids=["gov-wrapper", "gov-list", "python", "python-second-item", "table"],
)
async def test_the_list_wins_over_its_item(page_html, call, want, first):
    async with open_page(page_html) as page:
        service = Service(page, [LIST, OTHER], verdicts=[first, "match"])
        result = await service.call(FAR, **call)
        assert await _is(page, shipped(result), want), shipped(result)
        assert call["expected_text"] not in shipped(result)
        assert len(service.asked) == 2
        # asked for once more, the list stays
        service.verdicts = [first, "match"]
        again = await service.call(FAR, **call)
        assert not found(again) or await _is(page, shipped(again), want), shipped(again)


async def test_the_list_wins_in_a_frame():
    frame = (
        "<iframe id='shop' style='width:1700px;height:900px' "
        f'srcdoc="{html.escape(PYTHON, quote=True)}"></iframe>'
    )
    async with open_page(frame) as page:
        await page.frame_locator("#shop").locator("ul.menu").wait_for()
        service = Service(page, [LIST, OTHER], {3: "iframe"}, ["match", "match"])
        result = await service.call((800, 400), **PYTHON_CALL)
        inner = shipped(result).partition(" >>> ")[2]
        assert await page.frame_locator("#shop").locator(inner).evaluate("e => e.localName") == "ul"


@pytest.mark.parametrize("second", ["mismatch", "unsure", "skipped"])
async def test_the_item_ships_as_before_when_the_list_is_no_match(second):
    """Say "the passport result": the verifier knows that the list is not meant."""
    async with open_page(GOV) as page:
        service = Service(page, [LIST, OTHER], verdicts=["match", second, second])
        result = await service.call(FAR, **GOV_CALL)
        assert await _is(page, shipped(result), "li:first-child a"), shipped(result)
        assert [facts["tag"] for facts in service.asked[:2]] == ["a", "div"]


@pytest.mark.parametrize("words", ["the first results list", "the second results list"])
async def test_a_place_of_the_list_itself_means_the_list(words):
    async with open_page(PYTHON) as page:
        service = Service(page, [{**LIST, "description": words}, OTHER], verdicts=["match"] * 2)
        result = await service.call(FAR, **PYTHON_CALL)
        assert await _is(page, shipped(result), "ul.menu"), shipped(result)


WIDE = f"<main id='top'><ul>{PYTHON.partition('menu')[2].partition('>')[2].partition('</ul>')[0]}</ul></main>"
# two lines alike among other things are no list
PLAIN = f"<div class='card'><h3>Blue shoes</h3><b>New</b><p>Now $35</p><p>{MORE * 2}</p><button>Add</button></div>"
# the fields of a form stand in it like the items of a list
FIELDS = "".join(
    f"<div class='col'><label>{name}</label><input name='f{n}'><p>{MORE}</p></div>"
    for n, name in enumerate(["First name", "Last name", "Company", "City"])
)
SECTIONS = (
    "<div id='page'><section><h2>News</h2><p>Order 7 was sent</p></section>"
    f"<section><h2>Help</h2><div>{MORE * 2}</div></section><section><h2>Shop</h2></section></div>"
)


@pytest.mark.parametrize(
    "page_html, text, address, step, query",
    [
        (PYTHON, "Highlights: Old 2.4", "section.main-content", {}, ""),
        (GOV, "Renew your old pass", "id=content", {}, ""),
        (WIDE, "Highlights: Old 2.4", "id=top", {}, ""),
        (WIDE, "Highlights: Old 2.4", "css=body", {}, ""),
        (SECTIONS, "Order 7 was sent", "id=page", {}, ""),
        (CARD, "Now $35", "div.card", {}, ""),
        (PLAIN, "Now $35", "div.card", {}, ""),
        (TABLE, "Name", "id=staff", {}, ""),
        (f"<form class='row'>{FIELDS}</form>", "Last name", "form.row", {}, ""),
        (f"<fieldset>{FIELDS}</fieldset>", "Last name", "css=fieldset", {}, ""),
        # the step counts the items: the one at that place is meant
        (PYTHON, "Highlights: Old 2.4", "ul.menu", {"description": "the first search result"}, ""),
        (PYTHON, "PEP 318", "ul.menu", {"description": "result 2 on the search page"}, ""),
        # the step, or the user, names the text itself: that one item is meant
        (PYTHON, "PEP 318", "ul.menu", {"description": "the result 'pep 318' in the list"}, ""),
        (
            PYTHON,
            "PEP 318",
            "ul.menu",
            {},
            "search for enhancements and check that PEP 318 is shown",
        ),
        (PYTHON, "PEP 318", "ul.menu", {"locate_only": False}, ""),
        (PYTHON, "PEP 318", "ul.menu", {"locate_only": False, "action": "click"}, ""),
    ],
    ids=[
        "section",
        "content",
        "main",
        "body",
        "sections",
        "card",
        "plain-card",
        "table-head",
        "form",
        "fieldset",
        "first-result",
        "result-2",
        "named-by-the-step",
        "named-by-the-user",
        "value",
        "click",
    ],
)
async def test_the_inner_one_stays(monkeypatch, page_html, text, address, step, query):
    register = partial(page_service.register_custom_actions, user_query=query)
    monkeypatch.setattr(page_service, "register_custom_actions", register)
    async with open_page(page_html) as page:
        service = Service(page, [{**LIST, **step}, OTHER], verdicts=["match"])
        at = page.get_by_text(text, exact=True)
        box = await at.bounding_box()
        at = (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        result = await service.call(at, expected_text=text, candidate_locator=address)
        assert found(result), result.error
        assert len(service.asked) == 1
        assert await page.locator(shipped(result)).inner_text() == text
        assert not {"candidate_text_refused", "named_match"} & set(result.metadata)


async def test_a_list_that_shows_a_secret_is_not_asked_about():
    async with open_page(PYTHON.replace("<p>How", "<p>s3cret-word", 1)) as page:
        service = Service(page, [LIST, OTHER], verdicts=["match"], secrets={"PW": "s3cret-word"})
        result = await service.call(FAR, **PYTHON_CALL)
        assert len(service.asked) == 1 and await _is(page, shipped(result), "li:first-child a")

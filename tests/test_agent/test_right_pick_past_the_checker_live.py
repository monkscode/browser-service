"""Right elements the element verifier or the finder kept from a read (runs of 31 Dec 2026), and beside each the wrong
one that stays refused. The verifier's answers are scripted; what is tested is when it is asked, about what, and when
its "mismatch" is not the last word.

- a results list judged by its sort line (a94c8a62), and our own way out that was not taken;
- the agent's own right address, set aside for the number it sent beside it (c6419e8e).

    pytest tests/test_agent/test_right_pick_past_the_checker_live.py -m integration
"""

import pytest

from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = pytest.mark.integration


async def _is(page, locator, selector):
    """``locator`` finds exactly the one element ``selector`` finds."""
    target = await page.locator(selector).element_handle()
    return await page.locator(locator).evaluate_all(
        "(els, t) => els.length === 1 && els[0] === t", target
    )


def _table(heads, *rows, attrs="id=t"):
    head = "".join(f"<th>{h}</th>" for h in heads)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table {attrs}><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


# --- what the verifier sees of a list, and the way out we name ---

SORT = "Displaying results 1 - 25 | Sort Alphabetically | Sort by Release Date | Sort by Popularity"
BOOKS = (
    "<h1>Books search results</h1><ul class='results'>"
    f"<li class='nav'>{SORT}</li>"
    + "".join(
        f"<li class='booklink'><a href='#{n}'><span class='title'>{t}</span><br><span class='sub'>{a}</span><br>"
        f"<span class='extra'>{n}84 downloads</span></a></li>"
        for n, (t, a) in enumerate(
            [
                ("The Adventures of Sherlock Holmes", "Arthur Conan Doyle"),
                ("The Hound of the Baskervilles", "Arthur Conan Doyle"),
                ("A Study in Scarlet", "Arthur Conan Doyle"),
            ]
        )
    )
    + "</ul>"
)
MANY = BOOKS.replace(
    "</ul>",
    "<li class='booklink'><a href='#9'><span class='title'>The Hound of the Baskervilles</span></a></li></ul>",
)
RESULTS = {
    "id": "elem_1",
    "action": "get_text",
    "description": "search results list",
    "shows": "The Hound of the Baskervilles by Arthur Conan Doyle",
}
WAY_OUT = {"candidate_locator": "ul.results", "expected_text": "The Hound of the Baskervilles"}
HOUND = "li:nth-child(3) a"


async def _to_the_way_out(page, verdicts):
    """A service that was just told that its point is inside the box ul.results."""
    service = Service(
        page, [RESULTS, {"id": "elem_2"}], {7: HOUND, 8: "li:nth-child(4) a"}, verdicts
    )
    first = await service.call(HOUND, element_index=7, expected_text=RESULTS["shows"])
    assert not found(first) and "candidate_locator=ul.results" in first.error
    return service


async def test_the_way_out_passes_with_the_plans_own_words():
    """No line of the page is "... by Arthur Conan Doyle": the box is asked about all the same."""
    async with open_page(BOOKS) as page:
        service = await _to_the_way_out(page, ["match"])
        result = await service.call(
            "li:nth-child(4) a", candidate_locator="css=ul.results", expected_text=RESULTS["shows"]
        )
        assert found(result) and await _is(page, shipped(result), "ul.results"), result.error


@pytest.mark.parametrize("html", [BOOKS, MANY], ids=["text-once", "text-twice"])
async def test_the_way_out_we_name_is_asked_about_first(html):
    async with open_page(html) as page:
        service = await _to_the_way_out(page, ["match"])
        result = await service.call("li:nth-child(4) a", **WAY_OUT)
        assert found(result) and await _is(page, shipped(result), "ul.results"), result.error
        (facts,) = service.asked
        # the start of the list, and the piece with the words
        assert facts["tag"] == "ul" and facts["text"].startswith(SORT[:80])
        assert "The Hound of the Baskervilles Arthur Conan Doyle" in facts["text"] or html is MANY
        assert len(facts["text"]) < 80 + 3 + 60 + 80 + 80


async def test_a_box_the_checker_refused_is_no_way_out_again():
    async with open_page(MANY) as page:
        service = await _to_the_way_out(page, ["mismatch"])
        again = await service.call("li:nth-child(4) a", **WAY_OUT)
        assert not found(again) and "is not the one the step means" in again.error
        assert "candidate_locator=ul.results" not in again.error
        assert [facts["tag"] for facts in service.asked] == ["ul"]


async def test_another_address_than_the_named_box_goes_the_old_way():
    async with open_page(BOOKS) as page:
        service = await _to_the_way_out(page, ["match"])
        result = await service.call(
            HOUND, candidate_locator="li:nth-child(3) a", expected_text=WAY_OUT["expected_text"]
        )
        assert not found(result) or not await _is(page, shipped(result), "ul.results")


@pytest.mark.parametrize(
    "step, target, text, shown",
    [
        # a value step: the words do not speak for the box around the value
        ("total of the order", "#box", "Total $30", False),
        ("orders list", "#box", "Total $30", True),
        # a letter that is two when lowered
        ("orders list", "#box", "Straße $9", True),
        # in the first 80 characters, or nowhere: as before
        ("orders list", "#box", "Displaying results", False),
    ],
    ids=["value-step", "list-step", "sharp-s", "at-the-start"],
)
async def test_the_words_are_shown_for_a_list_only(step, target, text, shown):
    html = f"<ul id=box><li>{SORT}</li><li>Total $30</li><li>Straße $9</li></ul>"
    async with open_page(html) as page:
        spec = {"id": "elem_1", "action": "get_text", "description": step}
        service = Service(page, [spec, {"id": "elem_2"}], {7: target}, ["match"])
        await service.call(target, element_index=7, expected_text=text, candidate_locator="#box")
        for facts in service.asked:
            if facts["tag"] == "ul":
                assert (text in facts["text"] and text not in SORT) is shown
                assert shown or facts["text"] == SORT[:80].strip()
        assert service.asked


# --- the agent's own address after a refusal ---

ALBUMS = "<h1>Search results</h1>" + _table(
    ("Release group", "Artist", "Type"),
    ("Abbey Road", "The Beatles", "Album"),
    ("Abbey Road", "Booker T.", "Album"),
    ("Abbey Road 2", "Nobody", "Single"),
    attrs="class=tbl",
)
TABLE = {"id": "elem_1", "action": "get_text", "description": "search results table or list"}
IN_TABLE = {5: "thead tr", 6: "tbody tr:nth-child(2) td:nth-child(2)"}


@pytest.mark.parametrize(
    "at, call",
    [
        (
            "thead tr",
            {
                "element_index": 5,
                "expected_text": "Release group Artist Type",
                "is_collection": False,
            },
        ),
        (IN_TABLE[6], {"is_collection": False}),
        # python.org: the text sent is the heading over the list
        ("h1", {"expected_text": "Search results", "is_collection": False}),
    ],
    ids=["heading-row-by-number", "cell-by-point", "heading-over-it"],
)
async def test_the_agents_own_table_is_asked_about_after_the_refusal(at, call):
    async with open_page(ALBUMS) as page:
        service = Service(page, [TABLE, {"id": "elem_2"}], IN_TABLE, ["mismatch", "match"])
        result = await service.call(at, candidate_locator="css=table.tbl", **call)
        assert found(result) and await _is(page, shipped(result), "table.tbl"), result.error
        assert [facts["tag"] for facts in service.asked][1:] == ["table"]


@pytest.mark.parametrize("second", ["mismatch", "unsure"])
async def test_the_checker_decides_and_is_asked_once(second):
    async with open_page(ALBUMS) as page:
        service = Service(
            page, [TABLE, {"id": "elem_2"}], IN_TABLE, ["mismatch", second, "mismatch"]
        )
        call = {
            "candidate_locator": "css=table.tbl",
            "expected_text": "Release group Artist Type",
            "is_collection": False,
        }
        first = await service.call("thead tr", element_index=5, **call)
        assert not found(first) and "call find_unique_locator again" in first.error
        assert [facts["tag"] for facts in service.asked] == ["tr", "table"]
        if second == "mismatch":
            last = await service.call("thead tr", element_index=5, **call)
            assert not found(last)
            assert [facts["tag"] for facts in service.asked] == ["tr", "table", "tr"]


SHOP = (
    # over 500 characters: the word check takes a shorter card for the text itself
    f"<div class=card id=a><h3>Shoe</h3><p class=was>Was $49</p><p class=now>Now $35</p><p>{'About it. ' * 60}</p></div>"
    "<div class=card id=b><h3>Hat</h3><p class=was>Was $20</p><p class=now>Now $10</p></div>"
    "<h4 id=total>Order total $45</h4>"
)
VALUE = {"id": "elem_1", "action": "get_text", "description": "the price of the shoe"}


@pytest.mark.parametrize(
    "at, call, want",
    [
        # by a point that was a guess: the address names another element
        ("#total", {"candidate_locator": "#a .now"}, "#a .now"),
        # the box around the refused pick, for a value: never
        ("#a .was", {"candidate_locator": "#a", "expected_text": "Was $49"}, None),
        # a number names an element too: the two contradict each other
        ("#total", {"candidate_locator": "#a .now", "element_index": 5}, None),
        # the address finds two, or shows another text
        ("#total", {"candidate_locator": ".now"}, None),
        ("#total", {"candidate_locator": "#a .now", "expected_text": "Order total $45"}, None),
    ],
    ids=["other-element", "box-of-a-value", "number", "two", "other-text"],
)
async def test_a_value_gets_the_address_never_the_box(at, call, want):
    async with open_page(SHOP) as page:
        service = Service(page, [VALUE, {"id": "elem_2"}], {5: "#total"}, ["mismatch", "match"])
        result = await service.call(at, **call)
        if want:
            assert found(result) and await _is(page, shipped(result), want), result.error
        else:
            assert not found(result), shipped(result)
            assert len(service.asked) == 1  # the refused pick, never the address


async def test_the_address_in_a_frame_of_another_site_is_asked_about():
    """The browser compares no elements of two sites: one of them never holds the other."""
    pages = {
        "http://a.test/": "<h4 id=total>Order total $45</h4><iframe id=shop src='http://b.test/' width=900 height=600></iframe>",
        "http://b.test/": SHOP.replace("id=total", "id=sum"),
    }
    async with open_page() as page:
        await page.route(
            "**/*",
            lambda route: route.fulfill(
                body=pages.get(route.request.url, ""), content_type="text/html"
            ),
        )
        await page.goto("http://a.test/")
        await page.frame_locator("#shop").locator("#a .now").wait_for()
        service = Service(page, [VALUE, {"id": "elem_2"}], {5: "#total"}, ["mismatch", "match"])
        result = await service.call("#total", candidate_locator="#shop >>> #a .now")
        assert found(result), result.error
        frame, _, inner = shipped(result).partition(" >>> ")
        assert await page.frame_locator(frame).locator(inner).inner_text() == "Now $35"

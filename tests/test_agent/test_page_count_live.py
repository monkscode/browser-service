"""The page holds another number of elements than the test expects (``expects_count``), on real Chromium.

browser-service counts the group at the find call and asks the element verifier about three members. It
answers ``page_count``, and ``page_count_sure`` only when nothing speaks against that number: NLRF writes
a sure number into the test, so a wrong one would make a wrong test pass. The verifier's answers are
scripted here; the finder, the page and the counting are real.

    pytest tests/test_agent/test_page_count_live.py -m integration
"""

import logging
from unittest.mock import AsyncMock, patch

import pytest

from browser_service.agent import element_verifier, registration
from browser_service.agent.element_verifier import VerifierOutcome
from browser_service.prompts.workflow import build_workflow_prompt
from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = pytest.mark.integration

BOOKS = "book items in the book list on the first page"
LOGGER = "browser_service.agent.registration"


def books(n, cats=50, style="", tail=""):
    """A shop: a breadcrumb, a side menu, ``n`` book cards and a pager, as the public bench's page has them."""
    side = "".join(f"<li><a href='c{i}.html'>Category {i}</a></li>" for i in range(1, cats + 1))
    cards = "".join(
        f"<li class='col'><article class='product_pod'><a href='b{i}.html'><img alt='' width=60 height=60></a>"
        f"<h3><a href='b{i}.html' title='Book {i}'>Book {i}</a></h3><p>£{i}.00</p></article></li>"
        for i in range(1, n + 1)
    )
    return (
        "<style>body{margin:0;font:14px sans-serif}.wrap{display:flex}aside{width:300px}section{width:1400px}"
        "ol.row{display:grid;grid-template-columns:repeat(12,1fr);list-style:none;margin:0;padding:0}"
        f"{style}</style><ul class='crumbs'><li><a href='/'>Home</a></li><li class='active'>All products</li></ul>"
        f"<div class='wrap'><aside><ul class='nav'><li><a href='all.html'>Books</a><ul>{side}</ul></li></ul></aside>"
        f"<section><h1>All products</h1><ol class='row'>{cards}</ol>"
        "<ul class='pager'><li class='current'>Page 1 of 50</li><li class='next'><a href='p2.html'>next</a></li>"
        f"</ul></section></div>{tail}"
    )


def counted(expects=20, element_id="elem_1", description=BOOKS, **more):
    spec = {
        "id": element_id,
        "action": "get_text",
        "description": description,
        "group": True,
        "locate_only": True,
    }
    return {**spec, **({} if expects is None else {"expects_count": expects}), **more}


BOOK = {"element_index": 5, "candidate_locator": "css=article.product_pod", "is_collection": True}


async def _find(html, verdicts, element=None, at="article h3 a", before=None, **params):
    """One find call on ``html``: the result and the service."""
    async with open_page(html) as page:
        if before:
            await before(page)
        service = Service(page, [element or counted()], index={5: at}, verdicts=verdicts)
        return await service.call(at, **{**BOOK, **params}), service


async def _shipping(page, locator, expects=20):
    """One find call whose search answers ``locator``, whatever the page would have given."""
    engine = AsyncMock(
        return_value={
            "found": True,
            "validated": True,
            "element_type": "collection",
            "best_locator": locator,
        }
    )
    with patch("browser_service.agent.actions.find_unique_locator_action", new=engine):
        service = Service(page, [counted(expects)], verdicts=["match"])
        return await service.call((100, 100), is_collection=True), service


def _answer(result):
    return {k: v for k, v in (result.metadata or {}).items() if k.startswith("page_count")}


SURE = {"page_count": 55, "page_count_sure": True}


async def test_a_number_the_verifier_confirms_is_sure(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        result, service = await _find(books(55), ["match"])
    assert _answer(result) == SURE
    (facts,) = service.asked
    assert [facts[at]["text"].split(" £")[0] for at in ("first", "middle", "last")] == [
        "Book 1",
        "Book 28",
        "Book 55",
    ]
    assert "item_position" not in str(facts) and " of 55" not in str(facts)
    (line,) = [r.getMessage() for r in caplog.records if "page-count-differs" in r.getMessage()]
    assert "55" not in line and "20" not in line
    said = f"{result.extracted_content} {result.long_term_memory}"
    assert "55" not in said and "20" not in said


async def test_a_list_that_goes_on_below_the_view_is_whole():
    result, _ = await _find(
        books(55, style="ol.row{grid-template-columns:repeat(3,1fr)!important}"), ["match"]
    )
    assert _answer(result) == SURE


async def test_the_expected_number_asks_nobody_and_answers_nothing():
    result, service = await _find(books(20), ["mismatch"])
    assert found(result) and _answer(result) == {} and service.asked == []


async def test_a_plan_without_a_number_is_as_before():
    """The same reply, answer and prompt as for an element that carries a number nobody can use, and no count."""
    seen = []
    unusable = (None, True, "20", 0, -1, 20.5)
    with patch.object(registration, "_count_shown", new=AsyncMock(side_effect=AssertionError)):
        for expects in unusable:
            result, service = await _find(books(55), ["mismatch"], counted(expects))
            answer = {
                k: v for k, v in result.metadata.items() if "metrics" not in k
            }  # they hold times
            seen.append(({**result.model_dump(), "metadata": answer}, service.asked))
    first, *others = seen
    assert all(one == first for one in others) and found(result) and service.asked == []
    prompts = {
        build_workflow_prompt("Count them", "https://example.test", [counted(expects)])
        for expects in (*unusable, 20)
    }
    assert len(prompts) == 1


@pytest.mark.parametrize(
    "verdicts", [["unsure"], ["skipped"] * 2, None], ids=["unsure", "silent", "off"]
)
async def test_without_a_match_the_number_is_not_sure(verdicts):
    result, _ = await _find(books(55), verdicts)
    assert found(result) and _answer(result) == {"page_count": 55, "page_count_sure": False}


async def _scroll(page):
    await page.mouse.move(700, 500)
    await page.mouse.wheel(0, 300)
    await page.wait_for_function("scrollY > 0")


async def _scroll_the_box(page):
    await page.evaluate("document.querySelector('ol.row').scrollTop = 40")


LATE = (
    "<script>setTimeout(()=>{const o=document.querySelector('ol.row');for(let i=0;i<%d;i++)"
    "o.append(o.firstElementChild.cloneNode(true))},1500)</script>"
)
CLOSED = "ol.row{max-height:0;overflow:hidden}"
NOT_WHOLE = {
    # 21 shown; with just the expected 20 shown the hidden ones are left out (test_shown_group_live.py)
    "34 hidden": (books(55, style="ol.row>li:nth-child(n+22){display:none}"), 55, None, {}),
    "35 see-through": (books(55, style="ol.row>li:nth-child(n+21){opacity:0}"), 55, None, {}),
    "35 cut off by a closed panel": (
        books(55, style="ol.row{height:180px;overflow:hidden}"),
        55,
        None,
        {},
    ),
    "still arriving": (books(12) + LATE % 3, 15, None, {}),
    "the page is scrolled": (books(55, style="section{height:4000px}"), 55, _scroll, {}),
    "its box is scrolled": (
        books(55, style="ol.row{height:200px;overflow:auto}"),
        55,
        _scroll_the_box,
        {},
    ),
    "one of the group": (books(20), 1, None, {"candidate_locator": "css=ol.row"}),
    "a part of the group": (
        books(20),
        4,
        None,
        {"candidate_locator": "css=ol.row > li:nth-child(-n+4) > article"},
    ),
    "a part, the last one marked": (
        books(21, tail="<script>document.querySelector('article').classList.add('sale')</script>"),
        20,
        None,
        {"candidate_locator": "xpath=//article[@class='product_pod']"},
    ),
    "a part of a group without classes": (
        books(20),
        7,
        None,
        {"candidate_locator": "css=aside ul ul > li:nth-child(-n+7)"},
    ),
}


@pytest.mark.parametrize("case", NOT_WHOLE)
async def test_a_number_the_page_does_not_really_show_is_not_sure(case):
    html, seen, before, params = NOT_WHOLE[case]
    expects = 19 if seen == 20 else 20
    async with open_page(html) as page:
        if before:
            await before(page)
        result, service = await _shipping(
            page, params.get("candidate_locator", "css=article.product_pod"), expects
        )
    assert _answer(result) == {"page_count": seen, "page_count_sure": False}
    assert len(service.asked) == 1


async def test_one_result_beside_another_list_is_not_sure():
    """bs #47: `ol > li` finds the one result and the 3 items of the other panel. A sure 4 would go into the test."""
    items = "".join(f"<li>{i} items</li>" for i in range(3))
    html = (
        "<div class=dash><div class=card><h2>Results</h2><ol><li><a href=#>Ann Lee</a></li></ol></div>"
        f"<div class=card><h2>Other</h2><ol>{items}</ol></div></div>"
    )
    step = counted(1, description="all result items")
    result, _ = await _find(html, ["match"], step, at="a", candidate_locator=None)
    assert shipped(result) == "ol > li"
    assert _answer(result) == {"page_count": 4, "page_count_sure": False}


async def test_a_list_whose_last_rows_arrive_in_time_holds_the_expected_number():
    result, service = await _find(books(12) + LATE % 8, ["mismatch"])
    assert found(result) and _answer(result) == {} and service.asked == []


async def test_a_group_that_is_gone_is_no_number():
    gone = "<script>setTimeout(()=>document.querySelector('ol.row').remove(),1500)</script>"
    result, service = await _find(books(55) + gone, ["match"])
    assert _answer(result) == {} and service.asked == []


async def test_a_scroll_box_that_stands_at_its_top_is_whole():
    result, _ = await _find(books(55, style="ol.row{height:200px;overflow:auto}"), ["match"])
    assert _answer(result) == SURE


class Says(Service):
    """The verifier gives this reason with every "mismatch"."""

    reason = "the page shows 55 list entries, a menu, not 20 books"

    async def _verdict(self, *args):
        outcome = await super()._verdict(*args)
        return VerifierOutcome(
            outcome.verdict, self.reason if outcome.verdict == "mismatch" else ""
        )


async def test_the_menu_list_is_refused_and_the_agent_reads_no_number(caplog):
    """Bench q10, 1 Oct on: 55 entries of the menus, 20 books on the page. Two refusals are NOT FOUND."""
    async with open_page(books(20)) as page:
        service = Says(page, [counted()], index={5: "aside ul ul a"}, verdicts=["mismatch"] * 2)
        with caplog.at_level(logging.INFO, logger=LOGGER):
            results = [
                await service.call(
                    "aside ul ul a",
                    is_collection=True,
                    element_index=5,
                    candidate_locator="css=ul > li",
                )
                for _ in range(2)
            ]
    assert [found(r) for r in results] == [False, False]
    assert "a menu" in results[0].error and "NOT FOUND" in results[1].extracted_content
    for result in results:
        assert "55" not in result.extracted_content and "20" not in result.extracted_content
        assert "55" not in result.metadata["error"] and _answer(result) == {}
    told = [r.getMessage() for r in caplog.records if "lement" in r.getMessage()]
    assert not [line for line in told if "55 list" in line or "20 books" in line]


async def test_after_a_refusal_a_group_of_the_right_size_is_judged_too():
    """19 books and 20 categories: the second look must not ship the categories because they are 20."""
    async with open_page(books(19, cats=20)) as page:
        index = {5: "article h3 a", 7: "aside ul ul a"}
        service = Service(page, [counted()], index=index, verdicts=["mismatch", "mismatch"])
        await service.call("article h3 a", **BOOK)
        result = await service.call(
            "aside ul ul a", is_collection=True, element_index=7, candidate_locator="css=ul ul a"
        )
    assert not found(result) and len(service.asked) == 2
    assert service.asked[1]["first"]["text"] == "Category 1"


async def test_a_new_pick_after_a_proven_number_is_judged_on_its_own():
    """The first group was proven; the second one, of the expected size, is refused: the first stands. A third
    one the verifier says nothing about ships as before, and the earlier "match" is not its own."""
    async with open_page(
        books(55, cats=20) + "<div class='tags'>" + "<a href='#'>x</a>" * 7 + "</div>"
    ) as page:
        index = {5: "article h3 a", 7: "aside ul ul a", 9: "div.tags a"}
        verdicts = ["match", "mismatch", "skipped", "skipped"]
        service = Service(page, [counted()], index=index, verdicts=verdicts)
        first = await service.call("article h3 a", **BOOK)
        second = await service.call(
            "aside ul ul a", is_collection=True, element_index=7, candidate_locator="css=ul ul a"
        )
        third = await service.call(
            "div.tags a", is_collection=True, element_index=9, candidate_locator="css=div.tags > a"
        )
    assert _answer(first) == SURE and len(service.asked) == 4
    assert not second.metadata and "stands" in second.extracted_content
    assert _answer(third) == {"page_count": 7, "page_count_sure": False}


@pytest.mark.parametrize("verdicts", [["mismatch", "match"], ["mismatch", "skipped", "skipped"]])
async def test_a_group_the_verifier_refused_before_is_never_sure(verdicts):
    """The same pick again: a "match" ships it as before, silence never does."""
    async with open_page(books(55)) as page:
        service = Service(page, [counted()], index={5: "article h3 a"}, verdicts=list(verdicts))
        await service.call("article h3 a", **BOOK)
        again = await service.call("article h3 a", **BOOK)
    assert found(again) is (verdicts[1] == "match")
    assert _answer(again) == ({**SURE, "page_count_sure": False} if found(again) else {})


@pytest.mark.parametrize("n, sure", [(20, False), (55, True)])
async def test_a_second_group_is_sure_only_with_the_number_of_the_first(n, sure):
    """20 book cards were accepted, then the agent picks the 55 list entries: which of the two is it?"""
    async with open_page(
        books(n) + "<div class='tags'>" + "<a href='#'>x</a>" * 55 + "</div>"
    ) as page:
        index = {5: "article h3 a", 9: "div.tags a"}
        service = Service(page, [counted()], index=index, verdicts=["match"] * 2)
        first = await service.call("article h3 a", **BOOK)
        second = await service.call(
            "div.tags a", is_collection=True, element_index=9, candidate_locator="css=div.tags > a"
        )
    assert _answer(first) == (SURE if n == 55 else {})
    assert _answer(second) == {"page_count": 55, "page_count_sure": sure}


@pytest.mark.parametrize("verdict", ["match", "unsure"])
async def test_the_accepted_address_again_answers_what_was_proven_before(verdict):
    """The verifier is not asked again, and the page may have changed since: the first answer stands."""
    async with open_page(books(55)) as page:
        service = Service(page, [counted()], index={5: "article h3 a"}, verdicts=[verdict])
        first = await service.call("article h3 a", **BOOK)
        await page.evaluate("document.querySelector('ol.row > li').remove()")
        again = await service.call("article h3 a", **BOOK)
    assert shipped(again) == shipped(first) and len(service.asked) == 1
    assert _answer(again) == _answer(first) == {**SURE, "page_count_sure": verdict == "match"}


@pytest.mark.parametrize("scrolled", [0, 40])
async def test_inside_a_frame(scrolled):
    """A page scrolled around the frame may have grown as well: not sure."""
    inner = books(55).replace('"', "&quot;")
    html = f'<style>iframe{{width:1800px;height:2000px;border:0}}</style><iframe id="app" srcdoc="{inner}"></iframe>'
    async with open_page(html) as page:
        assert await page.evaluate(f"scrollTo(0, {scrolled}), scrollY") == scrolled
        index = {1: "iframe", 5: "iframe >>> article h3 a"}
        service = Service(page, [counted()], index=index, verdicts=["match"])
        result = await service.call("iframe >>> article h3 a", is_collection=True, element_index=5)
        assert " >>> " in shipped(result)
    assert _answer(result) == {**SURE, "page_count_sure": not scrolled}


async def test_inside_a_shadow_root_is_not_sure():
    """A group inside a shadow root may have more of its kind behind the next one, which nobody can see from it."""
    html = (
        "<div id='host'></div><script>document.querySelector('#host').attachShadow({mode: 'open'}).innerHTML ="
        " '<ul>' + '<li class=\"row\"><a href=\"#\">Row</a></li>'.repeat(9) + '</ul>'</script>"
    )
    async with open_page(html) as page:
        result, service = await _shipping(page, "css=li.row")
    assert _answer(result) == {"page_count": 9, "page_count_sure": False}
    assert service.asked[0]["last"]["text"] == "Row"


async def test_a_step_that_clicks_is_never_counted():
    """Its click may change what the test counts later; NLRF sends no number for it."""
    element = counted(action="click", description="book links", locate_only=False)
    result, service = await _find(
        books(55), ["match"] * 3, element, is_collection=None, candidate_locator=None
    )
    assert _answer(result) == {}
    assert not [facts for facts in service.asked if "middle" in facts]


async def test_two_elements_with_two_numbers():
    elements = [
        counted(20),
        counted(5, "elem_2", "category links in the side menu"),
    ]
    async with open_page(books(55, cats=50)) as page:
        index = {5: "article h3 a", 7: "aside ul ul a"}
        service = Service(page, elements, index=index, verdicts=["match", "unsure"])
        first = await service.call("article h3 a", **BOOK)
        second = await service.call(
            "aside ul ul a",
            "elem_2",
            is_collection=True,
            element_index=7,
            candidate_locator="css=ul ul a",
        )
    assert _answer(first) == SURE
    assert _answer(second) == {"page_count": 50, "page_count_sure": False}


async def test_the_middle_sample_is_the_member_unlike_the_others():
    """A total row among the data rows: the first, the 28th and the last would not show it."""
    rows = ["<tr class='book'><td>Book</td><td>1</td></tr>"] * 54
    for odd in (
        "<tr class='total'><td>Total</td><td>9</td></tr>",
        "<tr class='book'><td colspan=2>Total</td></tr>",
    ):
        html = f"<table><tbody>{''.join(rows[:9])}{odd}{''.join(rows[9:])}</tbody></table>"
        async with open_page(html) as page:
            facts = await element_verifier.read_group_facts(page.locator("tr"))
            assert [facts[at]["text"].split()[0] for at in facts] == ["Book", "Total", "Book"]
    async with open_page("<ul><li>a</li><li>b</li></ul>") as page:
        facts = await element_verifier.read_group_facts(page.locator("li"))
        assert [facts[at]["text"] for at in ("first", "last")] == ["a", "b"]
        assert await element_verifier.read_group_facts(page.locator("li.none")) is None


def cards(n, tag="div"):
    return "".join(
        f"<{tag} class='card'><h3>Thing {i}</h3><p class='price'>£{i}</p></{tag}>" for i in range(n)
    )


def rows(n, cls=""):
    return "".join(f"<tr{cls}><td>Order {i}</td><td>open</td></tr>" for i in range(n))


def striped(n, tag="tr", kind=""):
    cell = "td" if tag == "tr" else "p"
    return "".join(
        f"<{tag} class='{kind}{'odd' if i % 2 else 'even'}'><{cell}>Row {i}</{cell}></{tag}>"
        for i in range(1, n + 1)
    )


def grid(total, drawn, foot=""):
    """A data grid that draws only the rows in view: 52 px each, 600 px of them to see."""
    body = "".join(f"<div class='line' style='height:52px'>User {i}</div>" for i in range(drawn))
    return (
        f"<div style='height:600px;overflow:auto'><div style='height:{total * 52}px;position:relative'>"
        f"<div style='position:absolute;top:0;width:100%'>{body}</div></div>{foot}</div>"
    )


def parked(style):
    """The page's menu, and its copy for small screens beside the page."""
    menu = "".join(f"<li class='entry'><a href='#'>Entry {i}</a></li>" for i in range(5))
    aside = f"<nav style='position:fixed;top:0;width:280px;{style}'><ul>{menu}</ul></nav>"
    return f"<body style='margin:0'>{aside}<header><ul>{menu}</ul></header></body>"


HEAD = "<tr><th>Order</th><th>State</th></tr>"
FOOT = "<footer style='height:200px'>Imprint</footer>"
ENTRIES = "".join(f"<li><a href='#'>Item {i}</a></li>" for i in range(4))
NESTED = "<ul>" + f"<li><a href='#'>Group</a><ul>{ENTRIES}</ul></li>" * 5 + "</ul>"
LAID_OUT = "<h1>Shop</h1>" + f"<div class='row' style='display:flex'>{cards(3)}</div>" * 4
TWO_LINKS = "<li class='card'><a class='pic' href='#'>Picture</a><a href='#'>Title</a></li>" * 9
PINNED = "<div style='display:flex'>" + f"<div>{striped(10, 'div', 'line ')}</div>" * 2 + "</div>"
ROLES = (
    "<div role='row'><div role='columnheader'>Order</div></div>"
    + "<div role='row'><div role='cell'>Order</div></div>" * 9
)
TALL = grid(27, 16).replace("height:52px", "height:300px", 1)
LIST = f"<h1>Shop</h1><div class='list'>{cards(12)}"
# page, address, does the page show one whole list and nothing but it?
SHAPES = {
    "cards in one box": (f"{LIST}</div>", "div.card", True),
    "a price in each card": (f"{LIST}</div>", "div.card .price", True),
    "a pager in the same box": (f"{LIST}<div class='pages'>1 2 3</div></div>", "div.card", True),
    "an advert between": (
        f"{LIST}<div class='ad'>Buy now</div>{cards(3)}</div>",
        "div.card",
        False,
    ),
    "a wrapper for each line of cards": (LAID_OUT, "div.card", False),
    "two links in each card": (f"<ul>{TWO_LINKS}</ul>", "li.card a", False),
    "the first link of each card": (f"<ul>{TWO_LINKS}</ul>", "li.card a.pic", True),
    "every cell": (f"<table>{rows(9)}</table>", "td", False),
    "a pinned column": (PINNED, "div.line", False),
    "a table with a head": (
        f"<table><thead>{HEAD}</thead><tbody>{rows(9)}</tbody></table>",
        "tbody tr",
        True,
    ),
    "a head row in the body, left out": (f"<table>{HEAD}{rows(9)}</table>", "tr:has(td)", True),
    "a cell of each row": (f"<table>{HEAD}{rows(9)}</table>", "td:nth-child(1)", True),
    "a head row in the body, counted": (f"<table>{HEAD}{rows(9)}</table>", "tr", False),
    "a head row of cells, counted": (
        f"<table><thead><tr><td>Order</td></tr></thead>{rows(9)}</table>",
        "tr",
        False,
    ),
    "a head row by its role, counted": (f"<div>{ROLES}</div>", "[role=row]", False),
    "the rows below a head row by its role": (
        f"<div>{ROLES}</div>",
        "[role=row]:has([role=cell])",
        True,
    ),
    "the first of two tables": (
        f"<table>{rows(5)}</table><table>{rows(9)}</table>",
        "table:nth-child(1) tr",
        True,
    ),
    "two tables": (f"<table>{rows(5)}</table><table>{rows(9)}</table>", "tr", False),
    "two tables of a class": (
        f"<table>{rows(5, ' class=r')}</table><br><table>{rows(9, ' class=r')}</table>",
        "tr.r",
        False,
    ),
    "two sections": (
        f"<h2>New</h2><div>{cards(8)}</div><h2>Best</h2><div>{cards(8)}</div>",
        "div.card",
        False,
    ),
    "two sections in one box": (
        f"<div><h2>New</h2>{cards(5)}<h2>Best</h2>{cards(5)}</div>",
        "div.card",
        False,
    ),
    "two sections titled by boxes": (
        f"<div><div class='t'>New</div>{cards(5)}<div class='t'>Best</div>{cards(5)}</div>",
        "div.card",
        False,
    ),
    "two lists": (f"<ul>{cards(8, 'li')}</ul><ul>{cards(8, 'li')}</ul>", "li.card", False),
    "a nested menu": (NESTED, "li", False),
    "the links of a nested menu": (NESTED, "a", False),
    "the groups of a nested menu": (NESTED, "ul:has(ul) > li", True),
    "every other row": (f"<table>{striped(11)}</table>", "tr.odd", False),
    "every other box": (f"<div>{striped(11, 'div', 'line ')}</div>", "div.odd", False),
    "all but the marked entry": (
        f"<ul>{ENTRIES}<li class='now'>Now</li></ul>",
        "li:not(.now)",
        False,
    ),
    "related cards elsewhere": (
        f"{LIST}</div><h2>Related</h2><div>{cards(4)}</div>",
        ".list .card",
        False,
    ),
    "a grid that draws the rows in view": (grid(100, 14), "div.line", False),
    "the same with a foot in its box": (grid(100, 14, FOOT), "div.line", False),
    "a grid that draws all rows but one": (grid(15, 14), "div.line", False),
    "a grid of 22 with one tall row, 16 drawn": (TALL, "div.line", False),
    "a grid that draws all": (grid(14, 14), "div.line", True),
    "an app shell with a foot": (
        f"<main style='height:500px;overflow:auto'>{LIST}</div>{FOOT}</main>",
        "div.card",
        True,
    ),
    "a filler row": (
        f"<div style='height:300px;overflow:auto'><table>{rows(14)}<tr style='height:4000px'><td></td></tr></table></div>",
        "tr:has(td + td)",
        False,
    ),
    "a page that draws the rows in view": (
        f"<div style='height:9000px;position:relative'>{striped(20, 'div', 'x ')}</div>",
        "div > div",
        False,
    ),
    "the same with its rows in a wrapper": (
        f"<div style='height:9000px;position:relative'><div style='position:absolute;width:100%'>{striped(20, 'div', 'x ')}</div></div>{FOOT}",
        "div.x",
        False,
    ),
    "the same with a filler below": (
        f"<div><div>{striped(20, 'div', 'x ')}</div><div style='height:3600px'></div></div>",
        "div.x",
        False,
    ),
    "a menu parked left": (parked("left:-300px"), "li.entry", False),
    "a menu moved out": (parked("left:0;transform:translateX(-100%)"), "li.entry", False),
    "a menu parked right": (parked("right:-300px"), "li.entry", False),
}


@pytest.mark.parametrize("shape", SHAPES)
async def test_one_whole_list_and_nothing_but_it(shape):
    """The page's part of "sure". Each "no" here was, or could be, a wrong number in a test that passes."""
    html, address, whole = SHAPES[shape]
    async with open_page(html) as page:
        assert await page.locator(address).count() > 1
        assert await page.locator(address).evaluate_all(registration._WHOLE_GROUP_JS) is whole


async def test_a_silent_verifier_is_asked_about_a_group_once_more():
    """One timeout must not cost the owner's example its number."""
    result, service = await _find(books(55), ["skipped", "match"])
    assert _answer(result) == SURE and len(service.asked) == 2

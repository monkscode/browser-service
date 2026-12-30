"""One place finds a group (``locators/handlers/collection.py``), whatever the agent sent.

Until 26 Dec 2026 the rows of a table or a list were found in five places, each with its own order and
answer. One order now: the item that shows the words, walked up to its list; the class of the pointed
element; its own rows; the rows of the table around it, one row included. The addresses are the ones
that shipped before.

Real headless Chromium against inline HTML, marked integration (the fixture lane).
"""

import pytest
from playwright.async_api import async_playwright

from browser_service.locators.click_target import ELEMENT_DATA_JS
from browser_service.locators.handlers.collection import find_group, table_rows
from browser_service.locators.smart_locator import find_unique_locator_at_coordinates
from tests.test_agent.page_service import Service, shipped

pytestmark = pytest.mark.integration

NAMES = ("Ann Lee", "Bob Ray", "Cy Good")
ROWS = "all rows of the results table"


def _table(names, cls=""):
    rows = "".join(f"<tr{cls}><td>{n}</td><td>5</td></tr>" for n in names)
    return (
        f"<table><thead><tr><th>Name</th><th>Points</th></tr></thead><tbody>{rows}</tbody></table>"
    )


def _each(names, tag, attrs="", inner="{}"):
    return "".join(f"<{tag} {attrs}>{inner.format(n)}</{tag}>" for n in names)


REACT = "<div role=grid><div class=rt-tbody>{}</div></div>".format(
    _each(NAMES, "div", "class=rt-tr-group", "<div role=row><div role=gridcell>{}</div></div>")
)
ONE_ARIA_ROW = (
    "<div role=grid class=people><div role=row><b role=gridcell>Ann Lee</b></div><div>1</div></div>"
)
TWICE = f"<ul class=menu>{_each(('Shoes', 'Bags'), 'li')}</ul><ul class=results>{_each(('Shoes', 'Hats'), 'li')}</ul>"


@pytest.fixture
async def page():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        try:
            yield await browser.new_page(viewport={"width": 1280, "height": 900})
        finally:
            await browser.close()


async def _find(page, html, at, words=None, description=ROWS, frame=None, **kwargs):
    """The finder's answer for the agent's number of the first ``at``."""
    if frame:
        await page.set_content(f'<iframe id=app width=900 height=600 srcdoc="{html}"></iframe>')
    else:
        await page.set_content(html)
    root = page.frame_locator(frame) if frame else page
    here = root.locator(at).first
    box = await here.bounding_box()
    return await find_unique_locator_at_coordinates(
        **{
            "page": page,
            "x": box["x"] + box["width"] / 2,
            "y": box["y"] + box["height"] / 2,
            "element_id": "elem_1",
            "element_description": description,
            "expected_text": words,
            "element_data": await here.evaluate(ELEMENT_DATA_JS),
            "search_context": root,
            "iframe_context": frame,
            "is_collection": True,
            "step_action": "get_text",
            "by_index": True,
            **kwargs,
        }
    )


@pytest.mark.parametrize(
    "html, at, words, description, address, count",
    [
        (_table(NAMES), "td", None, ROWS, "tbody > tr", 3),
        (_table(NAMES), "td", "Bob Ray", ROWS, "tbody > tr", 3),
        (_table(NAMES), "tbody tr", "Ann Lee 5", ROWS, "tbody tr", 3),
        (_table(NAMES, " class=data-row"), "tbody tr", None, ROWS, "tbody tr", 3),
        (_table(NAMES), "th", None, ROWS, "tbody tr", 3),
        (_table(NAMES), "td", "words of no row", ROWS, "tbody tr", 3),
        (_table(NAMES[:1]), "td", "Ann Lee", ROWS, "tbody tr", 1),
        (REACT, "[role=gridcell]", "Bob Ray", ROWS, ".rt-tbody .rt-tr-group", 3),
        (ONE_ARIA_ROW, "b", "Ann Lee", "all people", '.people > [role="row"]', 1),
        (_each(NAMES, "div", "role=option"), "div", None, "all people", '[role="option"]', 3),
        (_each(NAMES, "p", "class=result-line"), "p", None, "all people", ".result-line", 3),
        (TWICE, ".results li", "Shoes", "all results", ".results > li", 2),
    ],
    ids="cell cell-words row-words classed-row heading other-words one-row react one-aria-row role class twice".split(),
)
async def test_the_address_of_a_group(page, html, at, words, description, address, count):
    result = await _find(page, html, at, words, description)
    assert (result["best_locator"], result["count"]) == (address, count)
    assert (result["element_type"], result["unique"]) == ("collection", False)
    assert result["all_locators"][0]["locator"] == address


async def test_a_table_in_a_frame_gives_its_rows_too(page):
    """Before, the rows around the point were read on the top page only."""
    result = await _find(page, _table(NAMES[:1]), "td", "words of no row", frame="iframe#app")
    assert (result["best_locator"], result["count"]) == ("iframe#app >>> tbody tr", 1)
    assert result["approach_metrics"]["locator_approach"] == "collection"


STAFF_AND_GUESTS = "".join(
    f"<table><tbody id={name}>{_each(rows, 'tr', '', '<td>{}</td><td>Guest</td>')}</tbody></table>"
    for name, rows in (("staff", NAMES), ("guests", ("Dan", "Eve")))
)


@pytest.mark.parametrize("frame", [None, "iframe#app"])
async def test_two_tables_on_one_page_are_not_counted_as_one(page, frame):
    """`tbody tr` is page-wide: it is an answer only when the pointed table holds every row it finds."""
    if frame:
        html = f'<iframe id=app width=900 height=600 srcdoc="{STAFF_AND_GUESTS}"></iframe>'
    else:
        html = STAFF_AND_GUESTS
    await page.set_content(html)
    at = "iframe#app >>> #guests tr" if frame else "#guests tr"
    step = {"id": "elem_1", "action": "get_text", "description": "rows of the guests table"}
    service = Service(page, [step], index={5: at} | ({1: frame} if frame else {}))
    result = await service.call(at, element_index=5, expected_text="Dan Guest", is_collection=True)
    assert (shipped(result).split(">>> ")[-1], result.metadata["count"]) == ("#guests > tr", 2)


async def test_the_heading_of_an_empty_table_is_no_row(page):
    await page.set_content(_table(()))
    assert await table_rows(page, page.locator("th").first, ROWS) is None


async def test_the_rows_around_the_point_need_a_table_word(page):
    await page.set_content(_table(NAMES))
    cell = page.locator("td").first
    assert (await table_rows(page, cell, ROWS))["count"] == 3
    assert await table_rows(page, cell, "all people") is None


async def test_a_row_that_is_the_only_one_counts_only_for_a_group(page):
    await page.set_content(ONE_ARIA_ROW)
    assert await find_group(page, "Ann Lee", None, "all people") is None
    assert (await find_group(page, "Ann Lee", None, "all people", flagged=True))["count"] == 1


async def test_a_click_does_not_get_the_rows_around_the_point(page):
    result = await _find(page, _table(NAMES), "th", performed=True, step_action="click")
    assert result["element_type"] != "collection"


@pytest.mark.parametrize("mark, many", [(False, False), (None, True)])
async def test_one_element_by_the_plan_never_gets_the_rows(page, mark, many):
    """No mark: an older NLRF, whose description words still vote."""
    result = await _find(page, _table(NAMES), "td", "Bob", is_collection=False, group_mark=mark)
    assert (result.get("element_type") == "collection") is many


async def test_a_class_counts_only_when_an_item_shows_the_words(page):
    await page.set_content(_each(NAMES, "p", "class=result-line"))
    data = {"tagName": "p", "className": "result-line"}
    assert (await find_group(page, "Ann Lee", data, "all people"))["locator"] == ".result-line"
    assert await find_group(page, "Dee Fox", data, "all people") is None


async def test_the_row_around_a_drawn_dropdown_is_no_group(page):
    """The point of a drawn dropdown can land on its outer Bootstrap row."""
    await page.set_content(_each(NAMES, "div", "class='form-group row'"))
    data = {"tagName": "div", "className": "form-group row"}
    assert await find_group(page, None, data, "Rate Group dropdown") is None
    assert (await find_group(page, None, data, "all people"))["count"] == 3


def _panels(first, second="<p>x</p>"):
    return (
        f"<div class=dash><div class=card><h2>Results</h2>{first}</div>"
        f"<div class=card><h2>Other</h2>{second}</div></div>"
    )


ONE_RESULT = {
    "list": ("<ol><li><a href=#>Ann Lee</a></li></ol>", "ol > li"),
    "table": (
        "<table><tbody><tr class=data-row><td><a href=#>Ann Lee</a></td></tr></tbody></table>",
        "tbody > tr.data-row",
    ),
    "table with a heading in its body": (
        "<table><tr><th>Name</th></tr><tr class=data-row><td><a href=#>Ann Lee</a></td></tr></table>",
        "tbody > tr.data-row",
    ),
}
THREE_ITEMS = f"<ol>{_each(NAMES, 'li')}</ol>"


@pytest.mark.parametrize("words", [None, "Ann Lee"])
@pytest.mark.parametrize("second", ["<p>x</p>", THREE_ITEMS], ids=["text", "another-list"])
@pytest.mark.parametrize("name", ONE_RESULT)
async def test_the_one_result_is_the_group_not_the_panels_around_it(page, name, second, words):
    """bs #47: two dashboard panels were counted for the one result in the first. The address is page-wide: a list of
    the other panel counts too, and test_page_count_live.py holds that this number is not sure."""
    first, address = ONE_RESULT[name]
    result = await _find(page, _panels(first, second), "a", words, "all result items")
    assert (result["best_locator"], result["unique"]) == (address, False)
    others = 3 if name == "list" and second == THREE_ITEMS else 0
    assert await page.locator(address).count() == result["count"] == 1 + others


CARD_PARTS = {
    "a body in each": "<div class=card><div class=card-body><a href=#>{}</a></div></div>",
    "a badge beside the name": "<div class=card><b class=card-badge>New</b><a href=#>{}</a></div>",
    "a tag list of one": "<div class=card><ul class=tags><li><a href=#>{}</a></li></ul><p>£5</p></div>",
}


@pytest.mark.parametrize("name", CARD_PARTS)
async def test_a_part_that_each_card_has_leaves_the_cards_the_group(page, name):
    html = f"<div class=shop>{''.join(CARD_PARTS[name].format(n) for n in NAMES)}</div>"
    result = await _find(page, html, ".card a", None, "all people")
    assert (result["best_locator"], result["count"]) == (".shop > div.card", 3)


def _cards(first, other):
    return "".join((other if i else first).format(n) for i, n in enumerate(NAMES))


ONE_CARD_DIFFERS = {
    "a state class on its body": _cards(
        "<div class=card><div class='card-new card-body'><a href=#>{}</a></div></div>",
        "<div class=card><div class=card-body><a href=#>{}</a></div></div>",
    ),
    "a ribbon around its name": _cards(
        "<div class=card><div class=sale-item><a href=#>{}</a></div></div>",
        "<div class=card><a href=#>{}</a></div>",
    ),
    "a ribbon two levels down": _cards(
        "<div class=card><div class=in><div class=sale-item><a href=#>{}</a></div></div></div>",
        "<div class=card><div class=in><div><a href=#>{}</a></div></div></div>",
    ),
    "one author, the others two": _cards(
        "<div class=card><p><span class=author-item><a href=#>{}</a></span></p></div>",
        "<div class=card><p><span class=author-item>{}</span><span class=author-item>x</span></p></div>",
    ),
}


@pytest.mark.parametrize("name", ONE_CARD_DIFFERS)
async def test_a_part_only_the_pointed_card_has_leaves_the_cards_the_group(page, name):
    """Only a row or a list item can be alone in its list: the ribbon of one card is no group of one."""
    result = await _find(page, f"<div class=shop>{ONE_CARD_DIFFERS[name]}</div>", "a", None, "all")
    assert (result["best_locator"], result["count"]) == (".shop > div.card", 3)


async def test_a_badge_only_one_card_has_is_no_group(page):
    cards = _each(NAMES, "div", "class=card", "<a href=#>{}</a>")
    html = f"<div class=shop>{cards.replace('<a', '<b class=card-badge>New</b><a', 1)}</div>"
    result = await _find(page, html, ".card-badge", None, "all people")
    assert (result["best_locator"], result["count"]) == (".shop > div.card", 3)


ITEM = "<div role=listitem><a href=#>{}</a></div>"


@pytest.mark.parametrize(
    "card, listed",
    [
        (f"<div class=card><div role=list>{ITEM}</div><div>£5</div></div>", ".shop > div.card"),
        # the other cards hold two items or none of that role: no part that each card has
        (None, '[role="listitem"]'),
    ],
    ids=["one-in-each", "only-here"],
)
async def test_a_lone_item_known_by_its_role_is_compared_by_its_role(page, card, listed):
    other = "<div class=card><div>{}</div><div>£5</div></div>"
    first = f"<div class=card><div role=list>{ITEM}</div></div>"
    cards = "".join((card or (other if i else first)).format(n) for i, n in enumerate(NAMES))
    if card is None:
        cards += f"<div role=list>{ITEM.format('Dee')}</div>"
    result = await _find(page, f"<div class=shop>{cards}</div>", "a", None, "all people")
    assert result["best_locator"] == listed


async def test_the_rows_stay_the_group_for_a_lone_item_inside_one(page):
    """Only the first person has one tag, the others have two or none: the rows are the rows."""
    tags = ("<li><a href=#>new</a></li>", "<li>old</li><li>big</li>", "")
    rows = "".join(f"<tr><td><ul>{t}</ul></td><td>{n}</td></tr>" for n, t in zip(NAMES, tags))
    result = await _find(page, f"<table><tbody>{rows}</tbody></table>", "a", None)
    assert (result["best_locator"], result["count"]) == ("tbody > tr", 3)


async def test_a_pointed_element_that_cannot_be_looked_up_does_not_stop_the_search(page):
    """The frame may be gone in that moment: the group is searched without it."""
    await page.set_content(_table(NAMES, " class=person"))
    data = {"tagName": "tr", "className": "person", "xpath": "//tr[["}
    result = await find_group(page, None, data, ROWS)
    assert (result["locator"], result["count"]) == ("tbody tr", 3)


MENU = f"<ul>{_each(('Shoes', 'Bags', 'Hats', 'Belts'), 'li')}</ul>"
GRID = _each(NAMES, "li", "class='col-xs-6 col-sm-4'")
COLUMNS = _each(NAMES, "div", "class='col-xs-6 col-sm-4'")


async def test_a_grid_item_of_an_ol_does_not_bring_the_menu(page):
    """bs #46: `ul li` came first, and the pointed book is none of its items."""
    result = await _find(page, f"<aside>{MENU}</aside><ol class=row>{GRID}</ol>", "ol li")
    assert (result["best_locator"], result["count"]) == ("ol li", 3)


async def test_grid_columns_of_the_footer_are_not_the_cards(page):
    foot = f"<footer class=row>{COLUMNS}</footer>"
    result = await _find(page, f"<div class=row>{COLUMNS}</div>{foot}", "div.row > div")
    assert result.get("best_locator") != ".col-xs-6"
    # two rows of one grid are one group, as before
    two = f"<main><div class=row>{COLUMNS}</div><div class=row>{COLUMNS}</div></main>"
    result = await _find(page, two, "div.row > div")
    assert (result["best_locator"], result["count"]) == (".col-xs-6", 6)

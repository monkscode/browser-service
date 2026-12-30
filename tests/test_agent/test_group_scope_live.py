"""A group stays inside the table or list the agent pointed at (``locators/group_scope.py``), through the
registered action on real Chromium. Every group way answers ``tbody > tr``, ``ul li`` or the model's own
``tbody tr``: on a page with two tables that is the rows of both.

Both directions: the pointed table alone ships, and what really means more than one list ships as before.

    pytest tests/test_agent/test_group_scope_live.py -m fixture
"""

import logging
from unittest.mock import patch

import pytest

from browser_service.agent import registration
from tests.test_agent.page_service import Service, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

STYLE = "<style>td,li,div{padding:4px}</style>"
ROWS = "all rows of the results table"
ITEMS = "all items of the list"


def table(cls, names, inside="tbody", more=""):
    rows = "".join(f"<tr><td>{n}</td></tr>" for n in names)
    return f"<table class='{cls}'{more}><{inside}>{rows}</{inside}></table>"


def ul(names, attrs="", item=""):
    return f"<ul {attrs}>" + "".join(f"<li {item}>{n}</li>" for n in names) + "</ul>"


A, B = ["Ann Lee", "Bob Ray"], ["Cy Good", "Dee Fox", "Eve Hill"]
TWO = table("A", A) + table("B", B)
NAV = "<nav>" + ul(["<a href='#h'>Home page</a>", "<a href='#p'>Help page</a>"]) + "</nav>"
SHOES = ["Red shoes", "Blue shoes", "Tan shoes"]
LIST = f"<main>{ul(SHOES)}</main>"

# boxes that look the same are the cards, days or months of one group as often as two groups: they stay together
SAME = table("sorter", A, more=" id=t1") + table("sorter", B, more=" id=t2")
BLOCKS = f"<h3>Colours</h3>{ul(A, 'class=block')}<h3>Sizes</h3>{ul(B, 'class=block id=s2')}"
# how the agent calls -> the parameters beside the description
HOW = {
    "number": {"element_index": 5},
    "number+words": {"element_index": 5, "expected_text": True},
    "words+point": {"expected_text": True},
    "own locator": {"element_index": 5, "candidate_locator": True},
}


async def ship(
    html, at, want, description=ROWS, expects=None, own=None, frame=None, text=None, **params
):
    """One group call with ``at`` (its number 5): the result, how many of what it finds are ``want``, all it finds."""
    element = {"id": "elem_1", "action": "get_text", "description": description, "group": True}
    element |= {"locate_only": True} | ({"expects_count": expects} if expects else {})
    async with open_page(STYLE + html) as page:
        service = Service(page, [element], index={5: at} | ({1: "iframe"} if frame else {}))
        if params.get("expected_text") is True:
            params["expected_text"] = text or await service.find(at).inner_text()
        if params.get("candidate_locator") is True:
            params["candidate_locator"] = own
        result = await service.call(at, is_collection=True, **params)
        locator = shipped(result)
        assert locator, result.extracted_content
        root = page.frame_locator(frame) if frame else page
        if frame:
            assert locator.startswith(f"{frame} >>> ")
            locator = locator.split(" >>> ")[1]
        hits = await root.locator(locator).element_handles()
        right = [await h.evaluate("(e, css) => e.matches(css)", want) for h in hits]
        return result.metadata, sum(right), len(hits)


@pytest.mark.parametrize("how", HOW)
@pytest.mark.parametrize(
    "html, at, want, n, description, own",
    [
        (TWO, ".B tr", ".B tr", 3, ROWS, "tbody tr"),
        (TWO, ".A tr", ".A tr", 2, ROWS, "tbody tr"),
        (NAV + LIST, "main li", "main li", 3, ITEMS, "li"),
        (NAV + LIST, "main li", "main li", 3, ITEMS, "css=ul li"),
        (TWO, ".B tr", ".B tr", 3, ROWS, "xpath=//table/tbody/tr"),
        (table("B", B), "tr", "tr", 3, ROWS, "tbody tr"),
    ],
    ids=["second-table", "first-table", "menu-and-list", "css-prefix", "xpath", "one-table"],
)
async def test_the_group_is_the_pointed_box(html, at, want, n, description, own, how):
    result, right, found = await ship(html, at, want, description, own=own, **HOW[how])
    assert (right, found) == (n, n), result["best_locator"]
    # what is reported belongs to the address that ships
    assert result["count"] == n and result["element_type"] == "collection"
    (entry,) = result["all_locators"]
    assert (entry["locator"], entry["count"]) == (result["best_locator"], n)
    assert entry["stability"] == result["stability"]


async def test_one_table_keeps_todays_address():
    result, _, _ = await ship(table("B", B), "tr", "tr", element_index=5)
    assert result["best_locator"] == "tbody > tr"


async def test_an_address_by_place_is_called_so():
    """A plain list has no name of its own: its address is a path by place, and the label says it."""
    result, right, found = await ship(NAV + LIST, "main li", "main li", ITEMS, element_index=5)
    assert (right, found, result["stability"]) == (3, 3, "positional")
    named, _, _ = await ship(TWO, ".B tr", ".B tr", element_index=5)
    assert named["stability"] == "stable"


async def test_the_first_match_read_is_the_shipped_groups():
    """The tag and the text NLRF reads are the first member's of the pointed table, not of the page."""
    result, _, _ = await ship(TWO, ".B tr", ".B tr", own="tbody tr", **HOW["own locator"])
    assert result["element_info"]["text"] == "Cy Good"
    assert result["approach_metrics"]["element_tag"] == "tr"


FRAME = "<style>iframe{width:900px;height:600px;border:0}</style><iframe id='app' srcdoc=\"%s\"></iframe>"


@pytest.mark.parametrize("how", ["number", "words+point"])
async def test_inside_a_frame(how):
    html = FRAME % TWO
    _, right, found = await ship(
        html, "iframe >>> .B tr", ".B tr", frame='iframe[id="app"]', **HOW[how]
    )
    assert (right, found) == (3, 3)


# --- what stays as it is: the wide address was right, or nothing proves the box ---

LINKS = NAV + "<p><a href='#x'>Terms</a></p>" + f"<main>{ul(['<a href=#r>Red</a>'])}</main>"
TAGS = "".join(
    f"<li class='product'><h3>Shoe {n}</h3>{ul(['new', 'sale'], 'class=tags', 'class=tag')}</li>"
    for n in "ab"
)
DAYS = "".join(f"<h3>{d}</h3>{ul(o, 'class=orders')}" for d, o in (("Today", A), ("Monday", B)))
CUT = f"<div style='display:flex'>{ul(A, 'class=col')}{ul(B, 'class=col')}</div>"
CARDS = "".join(
    "<div class=row>" + "".join(f"<div class='card'>Shoe {r}{c}</div>" for c in "ab") + "</div>"
    for r in "12"
)
PRICES = "".join(
    f"<div class=card><h3>{shoe}</h3><ul class=facts><li>New</li><li class=price>{n}0</li></ul></div>"
    for n, shoe in enumerate(SHOES, 1)
)
SHADOW = "<div id=h></div><script>h.attachShadow({mode:'open'}).innerHTML=`%s`</script>"

KEPT = {
    "all-links-of-the-page": (LINKS, "nav a", "a", 4, "all links on the page", "a"),
    "all-links-all-in-lists": (
        NAV + LIST.replace("Red shoes", "<a href=#r>Red</a>"),
        "nav a",
        "a",
        3,
        "all links on the page",
        "a",
    ),
    "every-row-of-the-page": (TWO, ".B tr", "tr", 5, "every table row on the page", "tbody tr"),
    "rows-of-both-tables": (TWO, ".B tr", "tr", 5, "all rows of both tables", "tbody tr"),
    "rows-of-every-table": (TWO, ".B tr", "tr", 5, "all rows from every table", "tbody tr"),
    "items-of-each-list": (NAV + LIST, "main li", "li", 5, "all items from each list", "li"),
    "rows-of-every-table-of-the-grid": (TWO, ".B tr", "tr", 5)
    + ("all rows of every table in the grid", "tbody tr"),
    "tags-of-every-product": (f"<ul class=shop>{TAGS}</ul>", ".tag", ".tag", 4, "the tags", ".tag"),
    "orders-under-two-days": (DAYS, ".orders li", ".orders li", 5, "all orders", ".orders li"),
    "one-list-in-two-columns": (CUT, ".col li", ".col li", 5, ITEMS, ".col li"),
    "tags-list-of-every-product": (f"<ul class=shop>{TAGS}</ul>", ".tag", ".tag", 4)
    + ("all tags in the product list", ".tag"),
    "rows-of-tables-that-look-the-same": (SAME, "#t2 tr", "tr", 5, "all orders", "tbody tr"),
    "tables-that-look-the-same": (SAME, "#t2 tr", "tr", 5, ROWS, "tbody tr"),
    "lists-under-headings": (BLOCKS, "#s2 li", "li", 5, ITEMS, "li"),
    "a-price-in-every-card": (PRICES, ".price", ".price", 3)
    + ("all product prices in the product grid", ".price"),
    "cards-in-two-rows": (CARDS, ".card", ".card", 4, "all cards", ".card"),
    "several-bodies": (
        table("T", A).replace("</table>", "") + table("x", B).replace("<table class='x'>", ""),
        "tbody:nth-of-type(2) tr",
        "tr",
        5,
        ROWS,
        "tbody tr",
    ),
}


@pytest.mark.parametrize("case", KEPT)
async def test_what_means_more_than_one_list_stays(case):
    html, at, want, n, description, own = KEPT[case]
    result, right, found = await ship(
        html, at, want, description, element_index=5, candidate_locator=own
    )
    assert (right, found) == (n, n), result["best_locator"]
    assert result["best_locator"] == own


async def test_the_number_of_the_test_keeps_the_wide_address():
    call = {"element_index": 5}
    assert (await ship(TWO, ".B tr", "tr", expects=5, **call))[1:] == (5, 5)
    assert (await ship(TWO, ".B tr", "tr", "the 5 rows of the table", **call))[1:] == (5, 5)
    with patch.object(registration.asyncio, "sleep"):  # the count is read twice, 2 s apart
        assert (await ship(TWO, ".B tr", "tr", expects=7, **call))[1:] == (3, 3)


@pytest.mark.parametrize(
    "at, params",
    [
        ((960, 900), {"expected_text": "Dee Fox"}),  # a guessed point, on nothing
        (".A tr", {"expected_text": "Dee Fox"}),  # a guessed point, on the other table
        (".A tr", {"expected_text": "Dee Fox", "element_index": 5}),  # number and words disagree
    ],
    ids=["empty-point", "other-table", "number-against-words"],
)
async def test_without_proof_of_the_row_it_is_as_before(at, params, caplog):
    element = {"id": "elem_1", "action": "get_text", "description": ROWS, "group": True}
    with caplog.at_level(logging.INFO, logger="browser_service.locators.group_scope"):
        async with open_page(STYLE + TWO) as page:
            service = Service(page, [element], index={5: ".A tr"})
            result = await service.call(at, is_collection=True, **params)
            assert await page.locator(shipped(result)).count() == 5
    assert ("group-scope-kept" in caplog.text) or at == (960, 900)


async def test_a_list_in_a_shadow_root_is_right_or_as_before():
    html = NAV + SHADOW % ul(SHOES, "class=shoes")
    _, _, found = await ship(
        html, ".shoes li", "li", ITEMS, element_index=5, candidate_locator="li", text="Red shoes"
    )
    assert found in (3, 5)


async def test_a_virtual_grid_beside_another():
    def grid(cls, names):
        rows = "".join(
            f"<div role=row style='position:absolute;top:{30 * i}px'><span role=gridcell>{n}</span></div>"
            for i, n in enumerate(names)
        )
        return f"<div role=grid class='{cls}' style='position:relative;height:120px'>{rows}</div>"

    html = grid("staff", A) + grid("guests", B)
    call = {"element_index": 5, "candidate_locator": "[role=row]"}
    _, right, found = await ship(html, ".guests [role=row]", ".guests [role=row]", **call)
    assert (right, found) == (3, 3)

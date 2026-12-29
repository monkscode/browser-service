"""A pick that only its position tells apart keeps the part of the page it is in (bench q03, q04, 26 Dec 2026).

``tr:has-text("Smith") >> role=link[name="edit"] >> nth=0`` counts over both tables: when Smith leaves the first one
it clicks the second and passes. ``#table1 >> tr:has-text("Smith") >> role=link[name="edit"]`` finds nothing then.
Through the registered action on real Chromium.

    pytest tests/test_agent/test_position_in_its_part_live.py -m fixture
"""

import pytest

from tests.test_agent.page_service import Service, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]


def _table(attrs, names=("Bach", "Smith", "Doe")):
    rows = "".join(
        f"<tr><td>{n}</td><td><a href='#e'>edit</a> <a href='#d'>delete</a></td></tr>"
        for n in names
    )
    return f"<table {attrs}><thead><tr><th>Name</th><th>Action</th></tr></thead><tbody>{rows}</tbody></table>"


TWO = _table("id='table1' class='sorted'") + _table("id='table2' class='sorted'")
BARE = _table("") + _table("")
EDIT = "the 'edit' link in the row containing 'Smith' in the first table (Example 1)"
SMITH = "tr:has-text('Smith') a:has-text('edit')"
IN_ROWS = 'tr:has-text("Smith") >> role=link[name="edit"]'
LINK = "<a href='#s'>Solutions</a>"
NAV = f"<header><p>{LINK}</p><nav><ul><li>{LINK}</li></ul></nav></header><footer>{LINK}</footer>"
SOLUTIONS = "Solutions link in the top right navigation"


async def _click(page, at, text, words, row=None, action="click", **call):
    element = {"id": "elem_1", "action": action, "description": words, "group": False}
    result = await Service(page, [element], index={5: at}).call(
        at, expected_text=text, element_index=5, row_anchor_text=row, **call
    )
    return shipped(result)


@pytest.mark.parametrize("own", [False, True], ids=["no-address", "its-own"])
@pytest.mark.parametrize("table", [1, 2])
async def test_the_row_keeps_its_table(table, own):
    sent = f"xpath=//table[{table}]//tr[td[contains(., 'Smith')]]//a[text()='edit']"
    at, call = f"#table{table} {SMITH}", {"candidate_locator": sent} if own else {}
    async with open_page(TWO) as page:
        best = await _click(page, at, "edit", EDIT, "Smith", **call)
        assert best == f"#table{table} >> {IN_ROWS}"
        await page.evaluate(
            "t => document.querySelector(`#table${t} tbody`).children[1].remove()", table
        )
        assert await page.locator(best).count() == 0  # never the other table's link


async def test_a_table_without_an_address_stays_as_it_was():
    async with open_page(BARE) as page:
        for sent in (None, "xpath=(//tr[td[contains(., 'Smith')]]//a[text()='edit'])[1]"):
            best = await _click(
                page, f"{SMITH} >> nth=0", "edit", EDIT, "Smith", candidate_locator=sent
            )
            assert best == f"{IN_ROWS} >> nth=0"


async def test_a_row_does_not_keep_the_id_of_the_item_its_table_is_in():
    async with open_page(
        f"<div id='order-9'>{_table('')}</div><div id='order-8'>{_table('')}</div>"
    ) as page:
        best = await _click(page, f"{SMITH} >> nth=0", "edit", EDIT, "Smith")
        assert best == f"{IN_ROWS} >> nth=0"


@pytest.mark.parametrize(
    "ids, words",
    [
        (
            ("order-9", "order-8"),
            "the 'edit' link in the row containing 'Smith' in the latest order",
        ),
        (("ext-gen1042", "ext-gen1043"), EDIT),
    ],
    ids=["a table per item", "a generated id"],
)
async def test_a_row_does_not_keep_this_table_id(ids, words):
    async with open_page("".join(_table(f"id='{i}'") for i in ids)) as page:
        best = await _click(page, f"{SMITH} >> nth=0", "edit", words, "Smith")
        assert best == f"{IN_ROWS} >> nth=0"


CARDS = "".join(
    f"<div id='product-{i}' class='card'><h3>Shirt {i}</h3><button>Add</button></div>"
    for i in (1, 2, 3)
)
FORMS = (
    "<div id='billing'><p>Bill to</p><a href='#x'>Change</a></div>"
    "<div id='shipping'><p>Ship to</p><a href='#x'>Change</a></div>"
)
IDS = "".join(f"<div id='{i}'><a href='#x'>Change</a></div>" for i in ("ext-gen1042", "ember472"))
PLACES = {
    # the nearest landmark that holds one
    "nav": (NAV, "nav a", "Solutions", SOLUTIONS, 'nav >> role=link[name="Solutions"]'),
    "header": (
        f"<header><div>{LINK}</div></header><footer>{LINK}</footer>",
        "header a",
        "Solutions",
        SOLUTIONS,
        'header >> role=link[name="Solutions"]',
    ),
    "a hidden twin": (
        NAV.replace("<ul>", f"<ul><li style='display:none'>{LINK}</li>"),
        "nav a >> nth=1",
        "Solutions",
        SOLUTIONS,
        'nav >> role=link[name="Solutions"]',  # a role is never a hidden one's
    ),
    "two in the nav": (
        f"<nav>{LINK} {LINK}</nav>",
        "a >> nth=1",
        "Solutions",
        SOLUTIONS,
        'text="Solutions" >> nth=1',
    ),
    "an id of no named row": (
        FORMS,
        "#shipping a",
        "Change",
        "Change link of the address to ship to",
        'text="Change" >> nth=1',
    ),
    "a list id of no named row": (
        "".join(f"<ul id='{i}'><li><a href='#x'>Change</a></li></ul>" for i in ("bill", "ship")),
        "#ship a",
        "Change",
        "Change link of the address",
        'text="Change" >> nth=1',
    ),
    "a place asked for": (
        f"<nav>{LINK}</nav><footer>{LINK}</footer>",
        "nav a",
        "Solutions",
        "the first Solutions link",
        'text="Solutions" >> nth=0',
    ),
    "a card's own id": (
        CARDS,
        "#product-2 button",
        "Add",
        "Add button of Shirt 2",
        'text="Add" >> nth=1',
    ),
    "a card with one more class": (
        CARDS.replace("'card'", "'card on'", 1),
        "#product-1 button",
        "Add",
        "Add button of the first shirt",
        'text="Add" >> nth=0',
    ),
    "a place named by a later number word": (
        "<footer><a href='#o'>Solutions</a></footer><nav><a href='#n'>Solutions</a></nav>",
        "nav a",
        "Solutions",
        "the fourth Solutions link",
        'text="Solutions" >> nth=1',
    ),
    "a name that holds a number word": (
        "<footer><a href='#o'>Fifth Avenue</a></footer><nav><a href='#n'>Fifth Avenue</a></nav>",
        "nav a",
        "Fifth Avenue",
        "Fifth Avenue link in the navigation",
        'nav >> role=link[name="Fifth Avenue"]',
    ),
    "a newest item with its own id": (
        "".join(
            f"<li><div id='{i}'><h3>{i}</h3><a href='#o'>Open</a></div></li>"
            for i in ("spring", "autumn")
        ),
        "#spring a",
        "Open",
        "Open link of the top search result",
        'text="Open" >> nth=0',
    ),
    "a header inside an item": (
        "<article><header><a href='#o'>Open</a></header></article><article><a href='#o'>Open</a></article>",
        "article a >> nth=0",
        "Open",
        "Open link of the newest post",
        'text="Open" >> nth=0',
    ),
    "a generated id": (IDS, "a >> nth=0", "Change", "Change link", 'text="Change" >> nth=0'),
}


@pytest.mark.parametrize("case", PLACES)
async def test_the_part_of_the_page(case):
    html, at, text, words, want = PLACES[case]
    async with open_page(html) as page:
        assert await _click(page, at, text, words) == want


async def test_a_read_still_never_holds_its_value():
    async with open_page(NAV.replace("Solutions", "Total 12")) as page:
        best = await _click(
            page, "nav a", "Total 12", "the total in the navigation", action="get_text"
        )
        assert best and "Total" not in best

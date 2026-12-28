"""An address that is right today and wrong tomorrow (demo rehearsal, 28 Dec 2026), through the registered action.

- an id a machine makes anew (a ULID in a test id, random hex behind an id) never ships while the element has another
  address: the id of one product changed between two runs 34 minutes apart;
- a click whose step names the element by its label ships the label, not the place STEP 0 found first;
- a read in a row that the step names ships the row by those words, not by its number, and never the value read.
Each new address is checked on the page as it is tomorrow: new ids, another order.

    pytest tests/test_agent/test_tomorrow_address_live.py -m fixture
"""

import pytest

from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]


async def _call(page, at, text, words, action="get_text", locate_only=False, **call):
    element = {
        "id": "elem_1",
        "action": action,
        "description": words,
        "group": False,
        "locate_only": locate_only,
    }
    call["element_index"] = 5
    result = await Service(
        page, [element], index={1: "iframe", 5: at} if ">>>" in at else {5: at}
    ).call(at, expected_text=text, **call)
    assert found(result)
    return shipped(result)


# --- ids a machine makes anew ------------------------------------------------------------------------------------

ULIDS = ["01MAWAJ82NQ056C5DDQMNRMWM8", "01MAWAJ82PEYB4XNQ3GZ2M8R7K", "01MAWAJ82QF7T9V1C5H6J0SD3A"]
TOOLS = ["Slip Joint", "Long Nose", "Water Pump"]
SHOP = "<div class='box' data-test='results'>{}</div>".format(
    "".join(
        f"<a class='card' data-test='item-{u}' href='#/item/{u}' style='display:block;width:300px'>"
        f"<img alt='{t}' width='300' height='150'><div class='body'><h5 data-test='item-name'>{t}</h5></div><span data-test='price'>$1{i}.15</span></a>"
        for i, (u, t) in enumerate(zip(ULIDS, TOOLS))
    )
)
NEW_IDS = """() => document.querySelectorAll('[data-test^=item-0]').forEach((e, i) => {
    e.dataset.test = 'item-01MAWE00ZZY35T0YANFFDH1R' + (10 + i); e.href = '#/' + e.dataset.test; })"""


@pytest.mark.parametrize("candidate", [None, f'[data-test="item-{ULIDS[1]}"]'])
async def test_a_read_of_a_product_does_not_ship_todays_id(candidate):
    async with open_page(SHOP) as page:
        best = await _call(
            page,
            "a.card >> nth=1",
            "Long Nose",
            "item name in the list",
            candidate_locator=candidate,
        )
        assert "01MAWAJ" not in best and "Long Nose" not in best
        await page.evaluate(NEW_IDS)
        assert "Long Nose" in await page.locator(best).inner_text()


@pytest.mark.parametrize("step", ["click", "wait"])
async def test_a_click_or_a_wait_names_the_product(step):
    async with open_page(SHOP) as page:
        kind = {"action": "click"} if step == "click" else {"locate_only": True}
        best = await _call(page, "a.card >> nth=1", "Long Nose", "the product Long Nose", **kind)
        assert best == 'a:has-text("Long Nose")'


async def test_a_field_whose_id_is_random_ships_its_name():
    field = """<form {}><label for="find-{}">Search</label>
        <input id="find-{}" name="words" type="search" role="combobox" aria-controls="find-{}__list"></form>"""
    twin = field.format("style='display:none'", *["f0900278"] * 3)
    async with open_page(twin + field.format("", *["cd832e5e"] * 3)) as page:
        best = await _call(page, "#find-cd832e5e", "Search", "search field", action="input")
        assert best == '[name="words"] >> visible=true'


# --- a place where the words are free ----------------------------------------------------------------------------

MENU = """<div class="wide"><div class="menu"><a href="#">CATEGORIES</a>
    <a href="#" id="item">Phones</a> <a href="#" id="item">Laptops</a> <a href="#" id="item">Monitors (3)</a>
    </div></div>"""
LAPTOPS, PLACE = "#item >> nth=1", "xpath=//div[1]/a[3]"


async def test_a_click_ships_the_label_not_the_place():
    async with open_page(MENU) as page:
        best = await _call(page, LAPTOPS, "Laptops", "Laptops link in the menu", action="click")
        assert best == 'text="Laptops"'


@pytest.mark.parametrize(
    "at, text, words, place",
    [
        (LAPTOPS, "Laptops", "third link in the menu, Laptops", PLACE),
        (LAPTOPS, "Laptops", "Laptops, link 3 of the menu", PLACE),
        (LAPTOPS, "Laptops", "the newest category", PLACE),  # the word is only the page's
        ("#item >> nth=2", "Monitors (3)", "Monitors (3) link", "xpath=//div[1]/a[4]"),
    ],
    ids=["ordinal", "number", "not named", "a text that changes"],
)
async def test_a_click_keeps_its_place(at, text, words, place):
    async with open_page(MENU) as page:
        assert await _call(page, at, text, words, action="click") == place


async def test_a_label_shown_twice_keeps_the_place():
    async with open_page(MENU + "<p><a href='#'>Laptops</a></p>") as page:
        best = await _call(page, LAPTOPS, "Laptops", "Laptops link in the menu", action="click")
        assert best == PLACE


async def test_a_link_in_a_frame_ships_its_words():
    nav = "<nav><ul><li><a href='#'>Home</a></li><li{}><a href='#p'>Full plan</a></li></ul></nav>"
    inner = nav.format("") + "<div>" + nav.format(" style='display:none'") + "</div>"
    async with open_page(
        f'<iframe id="shop" width="600" height="300" srcdoc="{inner}"></iframe>'
    ) as page:
        await page.frame_locator("#shop").locator("nav").first.wait_for()
        best = await _call(
            page,
            "#shop >>> li:nth-of-type(2) a",
            "Full plan",
            "'Full plan' link in the frame at the bottom of the page",
            action="click",
        )
        assert best == 'iframe[id="shop"] >>> text="Full plan" >> visible=true'


# --- a row the step names ----------------------------------------------------------------------------------------


def _table(attrs, rows):
    body = "".join(
        f"<tr class='{'odd' if i % 2 else 'even'}'>{''.join(f'<td>{c}</td>' for c in r)}</tr>"
        for i, r in enumerate(rows)
    )
    return f"<table {attrs}><thead><tr><th>Last</th><th>First</th><th>Due</th><th>Do</th></tr></thead><tbody>{body}</tbody></table>"


ROWS = [
    ("Smith", "John", "$50.00", "edit"),
    ("Bach", "Frank", "$51.00", "edit"),
    ("Doe", "Jason", "$100.00", "edit"),
    ("Conway", "Tim", "$50.00", "edit"),
]
TWO = _table("id='one'", ROWS) + _table("id='two'", ROWS[::-1])
DUE = "#one tbody tr:nth-of-type(3) td:nth-of-type(3)"
STEP = "due cell in the Jason Doe row in the first table"
NAMED = '#one >> tr:has-text("Doe"):has-text("Jason") >> td:nth-of-type(3)'
BY_PLACE = "#one >> tbody > tr.even >> nth=1 >> td:nth-of-type(3)"
REORDER = "() => document.querySelectorAll('tbody').forEach(b => b.prepend(b.lastElementChild))"


@pytest.mark.parametrize("anchor", [None, "Jason", "Jason Doe", "$100.00"])
async def test_a_read_in_a_named_row_ships_the_name(anchor):
    async with open_page(TWO) as page:
        best = await _call(page, DUE, "$100.00", STEP, row_anchor_text=anchor)
        assert best == NAMED
        await page.evaluate(REORDER)
        assert await page.locator(best).inner_text() == "$100.00"


async def test_the_agents_own_place_in_a_named_row_ships_the_name():
    async with open_page(TWO) as page:
        sent = "//table[@id='one']/tbody/tr[3]/td[3]"
        assert await _call(page, DUE, "$100.00", STEP, candidate_locator=sent) == NAMED


async def test_a_value_shown_in_two_rows_is_not_in_the_address():
    async with open_page(_table("id='one'", ROWS)) as page:
        best = await _call(
            page,
            "#one tbody tr:nth-of-type(4) td:nth-of-type(3)",
            "$50.00",
            "amount due in the row of Tim Conway",
            row_anchor_text="Conway",
        )
        assert "$50.00" not in best and best.startswith("tr:has-text(")
        await page.evaluate(REORDER)
        assert await page.locator(best).inner_text() == "$50.00"
        assert await page.locator(best).evaluate(
            "e => e.parentElement.innerText.includes('Conway')"
        )


@pytest.mark.parametrize(
    "words, rows",
    [
        ("amount due in the third row", ROWS),
        ("amount due in row 3 of the table, Doe", ROWS),
        ("amount due of the third customer, Jason Doe", ROWS),
        (STEP, [*ROWS, ("Doe", "Jason", "$7.00", "edit")]),  # the words are in two rows
        ("the first name beside $100.00", ROWS),
    ],
    ids=["ordinal", "number", "ordinal and name", "two such rows", "no name"],
)
async def test_a_row_keeps_its_place(words, rows):
    async with open_page(_table("id='one'", rows) + _table("id='two'", rows)) as page:
        assert await _call(page, DUE, "$100.00", words, row_anchor_text="Jason") == BY_PLACE


async def test_the_name_never_holds_the_value_read():
    async with open_page(TWO) as page:
        best = await _call(
            page,
            DUE.replace("(3) td:nth-of-type(3)", "(3) td:nth-of-type(1)"),
            "Doe",
            "last name in the row of Jason",
        )
        assert best == '#one >> tr:has-text("Jason") >> td:nth-of-type(1)'


async def test_a_card_the_step_names():
    cards = "".join(
        f"<div class='card'><h4>{n}</h4><b class='price'>{p}</b></div>"
        for n, p in (("Red Shirt", "$5"), ("Blue Top", "$7"), ("Green Hat", "$5"))
    )
    async with open_page(f"<main>{cards}</main>") as page:
        at = ".card:nth-of-type(2) .price"
        named = await _call(page, at, "$7", "price of the Blue Top")
        assert named == 'div.card:has-text("Blue Top") >> b.price'
        assert " >> nth=1 >> " in await _call(page, at, "$7", "price of the second product")


async def test_a_card_the_step_does_not_name_is_still_found():
    """The text finds only the title in the card, and the step's words are no label: today's address stays."""
    async with open_page(SHOP) as page:
        best = await _call(page, "a.card >> nth=1", "Long Nose", "second product", action="click")
        assert best == f'[data-test="item-{ULIDS[1]}"]'


async def test_a_named_row_in_a_frame():
    frame = f'<iframe id="shop" width="600" height="300" srcdoc="{_table("", ROWS)}"></iframe>'
    async with open_page(frame) as page:
        await page.frame_locator("#shop").locator("td").first.wait_for()
        at = "#shop >>> tbody tr:nth-of-type(3) td:nth-of-type(3)"
        best = await _call(page, at, "$100.00", "amount due in the row of Jason Doe")
        named = 'tr:has-text("Doe"):has-text("Jason") >> td:nth-of-type(3)'
        assert best == f'iframe[id="shop"] >>> {named}'


# --- what the page shows is a name, what the step counts is a place -----------------------------------------------


async def test_a_number_the_page_shows_names_its_row():
    orders = ["ORD-1A2B3C4D", "ORD-4F7A21B9", "ORD-9C0D11E2"]
    rows = [
        (o, "Ann", s, "<input type=checkbox>") for o, s in zip(orders, ("Open", "Paid", "Sent"))
    ]
    async with open_page(_table("id='one'", rows)) as page:
        row = "#one tbody tr:nth-of-type(2)"
        best = await _call(
            page, f"{row} input", orders[1], f"checkbox of {orders[1]}", action="check"
        )
        assert best == f'tr:has-text("{orders[1]}") >> input[type="checkbox"]'
        sent = f'#one >> tr:has-text("{orders[1]}") >> td:nth-of-type(3)'
        words = f"status of order {orders[1].lower()}"
        cell = f"{row} td:nth-of-type(3)"
        assert orders[1] in await _call(page, cell, "Paid", words, candidate_locator=sent)


@pytest.mark.parametrize(
    "words", ["first product name in the Phones category", "name of the latest product in Phones"]
)
async def test_a_card_the_step_counts_keeps_its_place(words):
    items = [("Pixel 9", "Phones"), ("Air 13", "Laptops"), ("Pro 16", "Laptops")]
    cards = "".join(
        f"<div class='card' style='margin:20px'><span class='chip'>{c}</span><h4>{n}</h4></div>"
        for n, c in items
    )
    async with open_page(f"<main>{cards}</main>") as page:
        best = await _call(page, ".card:nth-of-type(1) h4", "Pixel 9", words)
        assert best == "div.card >> nth=0 >> h4"


async def test_a_row_number_that_a_cell_shows_too_is_a_place():
    amounts = (5, 7, 3, 8, 6, 40, 41, 42, 43, 44, 10, 12, 45, 46)
    rows = [(f"Name {chr(65 + i)}", str(n), "Open", "edit") for i, n in enumerate(amounts)]
    async with open_page(_table("id='one'", rows)) as page:
        cell = "#one tbody tr:nth-of-type(12) td:nth-of-type(1)"
        best = await _call(page, cell, "Name L", "name in row 12 of the table")
        assert "has-text" not in best and await page.locator(best).inner_text() == "Name L"

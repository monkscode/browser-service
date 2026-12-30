"""A group step whose row text is the pointed item itself (run 71192b3f: "the titles of all the books" shipped
``article.product_pod >> nth=0 >> h3 > a``, one of twenty, and the test was green).

A row text names the row around the pointed element. The item's own text is a sample of the group: the call
answers as without it. Everything runs through the registered action on real pages.

    pytest tests/test_agent/test_group_row_text_live.py -m fixture
"""

import pytest

from browser_service.agent import registration
from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

NAMES = ["A Light in the Attic", "Tipping the Velvet", "Soumission", "Sharp Objects"]
LIGHT, CUT = NAMES[0], "A Light in the ..."
TITLE = "article.product_pod h3 a"
TITLES = "book title link in the product pod"
CARDS = "book cards on the page"


def _shop(cut=" ...", names=NAMES):
    cards = "".join(
        f"<li><article class='product_pod'><a href='c/{i}'><img class='thumbnail' alt='{n}' width=90 "
        f"height=90></a><h3><a href='c/{i}' title='{n}'>{n[:14] + cut if cut else n}</a></h3>"
        f"<p class='price_color'>£5{i}.77</p><button>Add to basket</button></article></li>"
        for i, n in enumerate(names)
    )
    return (
        "<style>ol{display:flex;gap:30px} li{list-style:none}</style><h1>All products</h1>"
        f"<section><ol class='row'>{cards}</ol></section>"
    )


def _people(names=("Smith", "Bach", "Conway"), link="edit"):
    rows = "".join(
        f"<tr><td class='ln'>{n}</td><td class='fn'>John</td>"
        f"<td class='ac'><a href='#e{i}'>{link}</a> <a href='#d{i}'>delete</a></td></tr>"
        for i, n in enumerate(names)
    )
    head = "<tr><th>Last Name</th><th>First Name</th><th>Action</th></tr>"
    return f"<style>td{{padding:12px}}</style><table><thead>{head}</thead><tbody>{rows}</tbody></table>"


async def _ask(page, words, at, mark=True, action="get_text", index=True, said=None, **params):
    """One call: (the locator shipped or None, how many elements it matches). ``said``: the agent's own
    description, else the step's words."""
    element = {"id": "elem_1", "action": action, "description": words}
    if mark != "none":
        element["group"] = mark
    service = Service(page, [element], index={5: at} if isinstance(at, str) else None)
    params = {"description": said, **params} if said else params
    number = {"element_index": 5} if index else {}
    result = await service.call(at, **number, **params)
    locator = shipped(result) if found(result) else None
    frame, _, inner = (locator or "").rpartition(" >>> ")
    root = page.frame_locator(frame) if frame else page
    return locator, await root.locator(inner).count() if locator else 0


@pytest.fixture
def asked(monkeypatch):
    """The row texts the rule looked at on the page."""
    texts, real = [], getattr(registration, "shows_row_text", None)

    async def spy(target, text):
        texts.append(text)
        return await real(target, text)

    monkeypatch.setattr(registration, "shows_row_text", spy, raising=False)
    return texts


# --- the item's own text: the whole group, as without a row text ---


@pytest.mark.parametrize("flag", [None, False, True])
@pytest.mark.parametrize(
    "address",
    [None, f"h3 a[title='{LIGHT}']", "article.product_pod >> nth=0 >> h3 > a"],
    ids=["no-address", "own-title", "first"],
)
async def test_the_title_of_the_pointed_book_is_no_row(address, flag):
    call = {"expected_text": CUT, "candidate_locator": address, "is_collection": flag}
    async with open_page(_shop()) as page:
        got = await _ask(page, TITLES, TITLE, row_anchor_text=LIGHT, **call)
        assert got[1] == len(NAMES), got
        assert got == await _ask(page, TITLES, TITLE, **call)


@pytest.mark.parametrize(
    "cut, row",
    [
        (" ...", LIGHT),
        ("…", LIGHT),
        ("", CUT),
        ("", "A Light in th…"),
        ("", LIGHT),
        ("", "a light IN the attic"),
        ("", "  A Light\n in the\u00a0 Attic "),
    ],
    ids=["page-cut", "page-cut-char", "row-cut", "row-cut-in-a-word", "equal", "case", "spaces"],
)
async def test_cut_ends_case_and_spaces_do_not_count(cut, row):
    html = _shop(cut).replace("title=", "data-t=")  # the shown text alone
    async with open_page(html) as page:
        assert (await _ask(page, TITLES, TITLE, row_anchor_text=row))[1] == len(NAMES)


@pytest.mark.parametrize(
    "words, at, call",
    [
        (CARDS, "article.product_pod", {}),
        (CARDS, "article.product_pod", {"expected_text": LIGHT}),
        (CARDS, "ol > li", {}),
        (TITLES, "article.product_pod", {"candidate_locator": ".product_pod h3 a"}),
        ("book cover images", "img", {}),
    ],
    ids=["card", "card-text", "item", "card-for-titles", "image-by-alt"],
)
async def test_a_card_or_a_picture_that_shows_the_text(words, at, call):
    async with open_page(_shop()) as page:
        assert (await _ask(page, words, at, row_anchor_text=LIGHT, **call))[1] == len(NAMES)


@pytest.mark.parametrize("index", [True, False], ids=["index", "point"])
async def test_the_whole_card_with_its_own_address_stays(index):
    """Run a2232fea: right before the rule too."""
    call = {"candidate_locator": "article.product_pod", "row_anchor_text": LIGHT}
    async with open_page(_shop()) as page:
        got = await _ask(page, CARDS, "article.product_pod", index=index, expected_text=CUT, **call)
        assert got == ("article.product_pod", len(NAMES))


async def test_without_a_number_the_element_under_the_point_tells():
    async with open_page(_shop()) as page:
        call = {"index": False, "expected_text": CUT, "row_anchor_text": LIGHT}
        assert (await _ask(page, TITLES, TITLE, **call))[1] == len(NAMES)


async def test_without_a_number_and_a_point_on_nothing_no_book_ships():
    """The stated limit: no element to look at. Not found, before the rule and after it."""
    async with open_page(_shop()) as page:
        call = {"index": False, "expected_text": LIGHT, "row_anchor_text": LIGHT}
        assert await _ask(page, TITLES, (1700, 900), **call) == (None, 0)


async def test_in_a_frame():
    inner = _shop().replace('"', "&quot;")
    html = f'<iframe id="app" style="width:1200px;height:600px" srcdoc="{inner}"></iframe>'
    async with open_page(html) as page:
        element = {"id": "elem_1", "action": "get_text", "description": TITLES, "group": True}
        at = f"iframe >>> {TITLE}"
        service = Service(page, [element], index={1: "iframe", 5: at})
        result = await service.call(at, element_index=5, expected_text=CUT, row_anchor_text=LIGHT)
        frame, _, locator = shipped(result).rpartition(" >>> ")
        assert await page.frame_locator(frame).locator(locator).count() == len(NAMES)


@pytest.mark.parametrize("row", [LIGHT, None], ids=["row-text", "words-only"])
@pytest.mark.parametrize(
    "said",
    [f"the title link in the item containing '{LIGHT}'", f"the title in the row with '{CUT}'"],
    ids=["whole", "cut"],
)
async def test_the_agents_description_does_not_bring_the_row_back(said, row):
    async with open_page(_shop()) as page:
        call = {"expected_text": CUT, "row_anchor_text": row}
        got = await _ask(page, TITLES, TITLE, said=said, **call)
        assert got[1] == len(NAMES), got
        assert got == await _ask(page, TITLES, TITLE, expected_text=CUT)


def _as_pixels(box):
    """The point whose numbers, read on the 0-1000 grid, are the box's centre in page pixels."""
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    return (x * 1.92, y * 1.08)


async def test_a_point_sent_in_pixels_tells_too():
    async with open_page(_shop()) as page:
        at = _as_pixels(await page.locator(TITLE).first.bounding_box())
        call = {"index": False, "expected_text": CUT}
        got = await _ask(page, TITLES, at, row_anchor_text=LIGHT, **call)
        assert got[1] == len(NAMES), got
        assert got == await _ask(page, TITLES, at, **call)


@pytest.mark.parametrize("flag", [None, False, True])
async def test_a_group_that_holds_one_item_now(flag):
    html = "<h1>Results</h1><div class='list'><div class='result-line'>Blue shirt</div></div>"
    async with open_page(html) as page:
        call = {"row_anchor_text": "Blue shirt", "is_collection": flag}
        got = await _ask(page, "search results", ".result-line", **call)
        assert got == ("div.result-line", 1)


# --- a real row: as before the rule (every locator below is what 1.0.81 ships) ---

# "all links in the first row": the step counts, so its place stays; a read never ships the text it reads
EDIT = "tbody > tr >> nth=0 >> td.ac:nth-of-type(3) > a:nth-of-type(1)"
FIRST_CELL = "tbody > tr >> nth=0 >> td.ln"
OF_SMITH = "all links in the row of Smith"
ROWS = {
    # A read never holds the value it reads ("edit"), also inside the named row (28 Dec 2026; it was EDIT).
    "a link": (
        _people(),
        OF_SMITH,
        ".ac a",
        "Smith",
        "edit",
        None,
        ('tr:has-text("Smith") >> td.ac:nth-of-type(3) > a:nth-of-type(1)', 1),
    ),
    "a link, the step does not say which row": (
        _people(),
        "all links in the first row",
        ".ac a",
        "Smith",
        "edit",
        None,
        (EDIT, 1),
    ),
    "the row's own address": (
        _people(),
        OF_SMITH,
        ".ac a",
        "Smith",
        "edit",
        "tr:has-text('Smith') >> a",
        ("tr:has-text('Smith') >> a", 2),
    ),
    "the row, named by the step": (
        _people(),
        OF_SMITH,
        "tbody tr",
        "Smith",
        None,
        None,
        ("xpath=//tbody[1]/tr[1]", 1),
    ),
    "its cell, named by the step": (
        _people(),
        "all cells in the row of Smith",
        ".ln",
        "Smith",
        "Smith",
        None,
        (FIRST_CELL, 1),
    ),
    "a menu of dots": (
        _people(link="..."),
        "all links in the first row",
        ".ac a",
        "Smith",
        None,
        None,
        ("xpath=//tr[1]/td[3]/a[1]", 1),
    ),
    "Ed is not Edit": (
        _people(("Ed", "Bach", "Conway"), "Edit"),
        "all links in the first row",
        ".ac a",
        "Ed",
        "Edit",
        None,
        ("tbody > tr >> nth=0 >> td.ac:nth-of-type(3) > a:nth-of-type(1)", 1),
    ),
    "1 is not 10": (
        _people(("1", "2", "3"), "10"),
        "all links in the first row",
        ".ac a",
        "1",
        "10",
        None,
        ("tbody > tr >> nth=0 >> td.ac:nth-of-type(3) > a:nth-of-type(1)", 1),
    ),
}


@pytest.mark.parametrize("sent", ["Smith...", "Smith…"])
@pytest.mark.parametrize("at", [".ln", "tbody tr"], ids=["cell", "row"])
async def test_a_row_the_step_names_in_full_and_the_page_shows_cut(at, sent):
    """The page shows "Smith..." for the step's "Smithsonian": one row's element, never all the rows."""
    async with open_page(_people(("Smith...", "Bach", "Conway"))) as page:
        words = "all cells in the row of Smithsonian"
        call = {"expected_text": "Smith..." if at == ".ln" else None}
        _, count = await _ask(page, words, at, row_anchor_text=sent, **call)
        assert count == 1


async def test_a_real_row_in_the_agents_description_stays():
    async with open_page(_people()) as page:
        call = {"said": "the 'edit' link in the row containing 'Smith'", "expected_text": "edit"}
        assert await _ask(page, "all links in the first row", ".ac a", **call) == (EDIT, 1)


async def test_a_link_whose_point_fits_both_ways_keeps_its_row():
    """The grid point lies on Smith's link; read as pixels it lies on the cell that shows "Smith"."""
    place = "<style>table{position:absolute;left:0;top:0} .ln{width:900px;height:500px} td{padding:0}</style>"
    async with open_page(place + _people()) as page:
        box = await page.locator(".ac a").first.bounding_box()
        at = (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        under = await page.evaluate(
            "([x, y]) => document.elementFromPoint(x, y).className", [at[0] / 1.92, at[1] / 1.08]
        )
        assert under == "ln"
        call = {"index": False, "row_anchor_text": "Smith", "expected_text": "edit"}
        assert await _ask(page, "all links in the first row", at, **call) == (EDIT, 1)


@pytest.mark.parametrize("name", ROWS)
async def test_a_real_row_stays_a_row(name):
    html, words, at, row, text, address, ships = ROWS[name]
    async with open_page(html) as page:
        call = {"expected_text": text, "candidate_locator": address}
        assert await _ask(page, words, at, row_anchor_text=row, **call) == ships


# --- the name in the cell beside: the row the agent happens to point at (run c5b309c5) ---

OFFICES = (("Airi Satou", "Accountant", "Tokyo"), ("Bruno Nash", "Engineer", "Tokyo"))
OFFICE = "office column cell in the table row"


def _staff():
    rows = "".join(f"<tr>{''.join(f'<td>{c}</td>' for c in row)}</tr>" for row in OFFICES)
    return f"<style>td{{padding:12px}}</style><table class=staff><tbody>{rows}</tbody></table>"


@pytest.mark.parametrize("flag", [None, False, True])
@pytest.mark.parametrize(
    "said", [None, "office cell in the row with 'Airi Satou'"], ids=["row-text", "in-its-words"]
)
async def test_a_name_read_off_the_row_makes_no_row(flag, said):
    """ "Check that every row shows Tokyo" got the cell of one row, and stayed green for the others."""
    async with open_page(_staff()) as page:
        call = {"expected_text": "Tokyo", "is_collection": flag, "said": said}
        call |= {} if said else {"row_anchor_text": "Airi Satou"}
        got = await _ask(page, OFFICE, "td:nth-child(3)", **call)
        assert got[1] == len(OFFICES), got
        assert "Airi" not in got[0]


@pytest.mark.parametrize(
    "words, row",
    [
        ("cells in the row of Airi Satou", "Airi Satou"),
        ("cells in the first row", "Airi Satou"),
        ("cells in the row of the Accountant", "Airi Satou"),
        (OFFICE, "Nobody Here"),
    ],
    ids=["named", "counted", "named-by-another-cell", "not-in-the-row"],
)
async def test_a_row_the_plan_means_stays(words, row):
    async with open_page(_staff()) as page:
        call = {"expected_text": "Tokyo", "row_anchor_text": row}
        _, count = await _ask(page, words, "td:nth-child(3)", **call)
        assert count <= 1


@pytest.mark.parametrize("flag", [None, True])
@pytest.mark.parametrize(
    "words, row",
    [
        ("cells in the row of Airi", "Airi Satou"),
        ("cells in the row for employee Satou", "Airi Satou"),
        ("cells of the row of order 1001", "#1001"),
        ("cells in the row of 2 January 2026", "2026-01-02"),
    ],
)
async def test_a_part_of_the_name_names_the_row(words, row, flag):
    html = _staff().replace("Airi Satou", row)
    async with open_page(html) as page:
        call = {"expected_text": "Tokyo", "row_anchor_text": row, "is_collection": flag}
        got = await _ask(page, words, "td:nth-child(3)", **call)
        assert got == (f'tr:has-text("{row}") >> td:nth-of-type(3)', 1)


# --- what the rule never touches ---


@pytest.mark.parametrize("flag", [None, False, True])
@pytest.mark.parametrize("mark", ["none", False])
async def test_without_the_mark_nothing_changes(mark, flag, asked):
    async with open_page(_people()) as page:
        call = {"expected_text": "Smith", "row_anchor_text": "Smith", "is_collection": flag}
        assert await _ask(page, "last name cell", ".ln", mark=mark, **call) == (FIRST_CELL, 1)
        assert asked == []


@pytest.mark.parametrize("flag", [None, False, True])
@pytest.mark.parametrize(
    "action, html, at, text",
    [
        ("click", _people(), ".ac a", "edit"),
        ("input", "<input class=q placeholder=Name><input class=q placeholder=City>", ".q", "Name"),
    ],
    ids=["click", "typing"],
)
async def test_a_step_that_acts_on_one_element_is_not_looked_at(
    action, html, at, text, flag, asked
):
    async with open_page(html) as page:
        call = {"expected_text": text, "row_anchor_text": text, "is_collection": flag}
        await _ask(page, "account settings", at, action=action, **call)
        assert asked == []


@pytest.mark.parametrize("row", [None, "", "  ", "..."])
async def test_no_row_text_no_look(row, asked):
    async with open_page(_shop()) as page:
        await _ask(page, TITLES, TITLE, expected_text=CUT, row_anchor_text=row)
        assert asked == []


async def test_an_element_that_cannot_be_read_keeps_the_row():
    async with open_page(_people()) as page:
        cell = await page.locator(".ln").first.element_handle()
        assert await registration.shows_row_text(cell, "Smith") is True
        assert await registration.shows_row_text(None, "Smith") is False
        await page.close()
        assert await registration.shows_row_text(cell, "Smith") is False

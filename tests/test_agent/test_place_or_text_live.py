"""A place is not an address when the step names the element by the text it shows (s1229-3), through the registered action.

"Pick the 20th of the current month" was saved as ``//tr[4]/td[1]/a``: the 20th of December 2026, another day in
January, and the test stayed green. The place came from the browser AI, or, inside a frame, from our own finder
(28 Dec 2026, jqueryui.com/datepicker: the AI sent ``text=20``, which "2026" matches too). Either way the text ships when
the step names the element by it and it finds that very element alone.

    pytest tests/test_agent/test_place_or_text_live.py -m fixture
"""

import pytest

from browser_service.agent.actions import _named_not_placed
from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

# The empty cells before the 1st: December 2026 starts on a Tuesday, January 2027 on a Friday.
DEC, JAN = 2, 5
DAY = "<a href='#'>{}</a>"
CELL, PLACE = "#cal tr:nth-child(4) td:nth-child(1)", "//tr[4]/td[1]/a"
STEP = "day 20 in the calendar table"


def rows(start, cell=DAY):
    days = [""] * start + [cell.format(d) for d in range(1, 32)]
    weeks = (days[i : i + 7] for i in range(0, len(days), 7))
    return "".join(f"<tr>{''.join(f'<td>{d}</td>' for d in week)}</tr>" for week in weeks)


def month(start=DEC, cell=DAY):
    return (
        f"<div id='cal'><b>December 2026</b><table><tbody>{rows(start, cell)}</tbody></table></div>"
    )


async def _call(page, at, text, candidate, words=STEP, action="click", **call):
    """The shipped address of one call. ``at``: the element the agent points at."""
    group = call.pop("group", False)
    step = {"id": "elem_1", "action": action, "description": words, "group": group}
    index = {1: "iframe", 7: at} if ">>>" in at else {7: at}
    call = {"element_index": 7, "expected_text": text, "candidate_locator": candidate, **call}
    result = await Service(page, [step, {"id": "elem_2"}], index).call(at, **call)
    assert found(result)
    return shipped(result)


@pytest.mark.parametrize(
    "candidate",
    [
        PLACE,
        "xpath=//table/tbody/tr[4]/td[1]/a",
        "(//td/a)[20]",
        "tbody tr:nth-child(4) td:nth-child(1) a",
        # an anchor names the calendar, the day is still found by its place
        "#cal tr:nth-child(4) td a >> nth=0",
        "//div[@id='cal']//tr[4]/td[1]/a",
    ],
)
async def test_a_day_ships_its_number_and_is_that_day_next_month(candidate):
    async with open_page(month()) as page:
        best = await _call(page, f"{CELL} a", "20", candidate)
        assert best == 'text="20"'
        await page.evaluate("html => document.querySelector('tbody').innerHTML = html", rows(JAN))
        assert await page.locator(best).inner_text() == "20"


@pytest.mark.parametrize(
    "words, text, candidate",
    [
        ("cell or link for the 20th day of the current month", "20", PLACE),
        ("20 December 2026 in the date picker", "20", PLACE),
        ("the Next link", "Next", "//div/a[2]"),
    ],
    ids=["an ordinal of the same number", "a date in words", "a label"],
)
async def test_the_step_names_it_in_other_words(words, text, candidate):
    async with open_page(month() + "<div><a href='#'>Prev</a> <a href='#'>Next</a></div>") as page:
        at = f"{CELL} a" if text == "20" else "div > a:nth-child(2)"
        assert await _call(page, at, text, candidate, words) == f'text="{text}"'


@pytest.mark.parametrize(
    "words, text",
    [
        ("the first link in row 4 of the calendar", "20"),  # the step asks for a place
        ("the 4th link of the first column, 20", "20"),
        ("day 20, link 1 of row 4", "20"),
        ("tomorrow's date in the calendar", "20"),  # the number is only today's
        ("the best price, $20", "$20"),  # a text that changes
    ],
)
async def test_a_place_that_the_step_means_stays(words, text):
    cell = "<a href='#'>${}</a>" if text == "$20" else DAY
    async with open_page(month(cell=cell)) as page:
        assert await _call(page, f"{CELL} a", text, PLACE, words) == PLACE


async def test_a_word_inside_another_word_is_no_name():
    """ "on" stands in "second": the step means a place, and tomorrow another lamp is On."""
    lamps = "<div class='l'><button>Off</button></div><div class='l'><button>On</button></div>"
    async with open_page(lamps) as page:
        words, place = "the second toggle button on the page", "xpath=(//div[@class='l']/button)[2]"
        assert await _call(page, ".l:nth-of-type(2) button", "On", place, words) == place


@pytest.mark.parametrize("words", ["the 20th link of the table", "link in the 20th row"])
async def test_an_ordinal_names_only_a_day(words):
    async with open_page(month()) as page:
        assert await _call(page, f"{CELL} a", "20", PLACE, words) == PLACE


async def test_the_place_is_kept_for_after_the_click():
    """A click that adds a second "Add row" makes the text two: click_address needs the place then."""
    async with open_page("<main><button>Add row</button></main>") as page:
        placed = {"best_locator": "//main/button[1]", "found": True}
        placed["all_locators"] = [
            {"locator": "//main/button[1]", "type": "candidate", "count": 31, "valid": False}
        ]
        named = await _named_not_placed(
            placed, "Add row button", "Add row", "click", page, None, None
        )
        assert named["best_locator"] == 'text="Add row"'
        assert [x["locator"] for x in named["all_locators"]] == [
            'text="Add row"',
            "//main/button[1]",
        ]
        # the text was looked up on its own: a failed place before it says nothing about it
        proof = {"count": 1, "unique": True, "valid": True, "validated": True}
        assert proof.items() <= named["all_locators"][0].items()
        assert named["all_locators"][1]["valid"] is False


async def test_a_date_that_the_page_does_not_show_keeps_the_place():
    """The words of a label for screen readers: no text of the page is "20 December 2026"."""
    cell = "<a href='#' aria-label='{0} December 2026'>{0}</a>"
    async with open_page(month(cell=cell)) as page:
        words = "20 December 2026 in the calendar"
        assert await _call(page, f"{CELL} a", "20 December 2026", PLACE, words) == PLACE


@pytest.mark.parametrize(
    "more", ["<p>20</p>", month().replace("id='cal'", "")], ids=["price", "month"]
)
async def test_a_number_shown_twice_keeps_the_place(more):
    async with open_page(month() + more) as page:
        place = "#cal tr:nth-child(4) td:nth-child(1) a"
        assert await _call(page, f"{CELL} a", "20", place) == place


async def test_a_text_that_finds_another_element_keeps_the_place():
    """The one "20" of the page is a price; the day under the point says "Twenty" to the eye, "20" to a reader."""
    page_html = month().replace(">20<", " title='20'>Twenty<") + "<p>20</p>"
    async with open_page(page_html) as page:
        assert await _call(page, f"{CELL} a", "20", PLACE) == PLACE


@pytest.mark.parametrize(
    "at, candidate, best",
    [
        # the cell of the link pointed at: our own finder names the link, by its role
        (f"{CELL} a", "//tr[4]/td[1]", 'role=link[name="20"]'),
        (CELL, "//tr[4]/td[1]", 'td:has-text("20")'),  # the cell itself, a link inside it
    ],
    ids=["points at the link", "points at the cell"],
)
async def test_a_link_inside_the_cell_and_the_cell(at, candidate, best):
    async with open_page(month()) as page:
        assert await _call(page, at, "20", candidate) == best


async def test_a_cell_that_shows_a_price_too():
    """The number stands in a part of the cell, and day 2 costs "$20": no cell is found by "20" alone. shortcut: the place stays, upgrade if a real calendar shows it."""
    cell = "<div>{0}</div><div>${0}0</div>"
    async with open_page(month(cell=cell)) as page:
        assert await _call(page, CELL, "20", "//tr[4]/td[1]") == "//tr[4]/td[1]"


async def test_a_cell_without_a_link_ships_its_number():
    async with open_page(month(cell="{}")) as page:
        assert await _call(page, CELL, "20", "//tr[4]/td[1]") == 'text="20"'


async def test_blanks_around_the_number():
    async with open_page(month(cell="<a href='#'>\n   {} </a>")) as page:
        assert await _call(page, f"{CELL} a", " 20 ", PLACE) == 'text="20"'


async def test_a_hidden_twin():
    twin = month().replace("id='cal'", "style='display:none'")
    async with open_page(month() + twin) as page:
        best = await _call(page, f"{CELL} a", "20", "#cal tr:nth-child(4) td:nth-child(1) a")
        assert best == 'text="20" >> visible=true'


@pytest.mark.parametrize("candidate", [PLACE, "iframe.demo >>> text=20", None])
async def test_a_day_in_a_frame(candidate):
    """The recorded case: in a frame our own finder gave the place, whatever the AI sent."""
    srcdoc = month().replace('"', "&quot;")
    async with open_page(
        f'<iframe class="demo" width="600" height="400" srcdoc="{srcdoc}"></iframe>'
    ) as page:
        await page.frame_locator(".demo").locator("table").wait_for()
        best = await _call(page, f".demo >>> {CELL} a", "20", candidate)
        assert best == 'iframe.demo >>> text="20"'


async def test_a_read_never_ships_the_value_it_reads():
    async with open_page(month()) as page:
        best = await _call(page, f"{CELL} a", "20", PLACE, "the day 20", "get_text")
        assert best == PLACE


async def test_a_field_is_not_named_by_the_text_that_typing_replaces():
    field = "<form><p>Note</p><div contenteditable='true'>Write here</div></form>"
    async with open_page(field) as page:
        words = "the 'Write here' area"
        best = await _call(page, "form div", "Write here", "//form/div[1]", words, "input")
        assert best == "//form/div[1]"


async def test_a_group_step_stays_as_it_is():
    async with open_page(month()) as page:
        call = {"action": "get_text", "group": True, "is_collection": True}
        best = await _call(page, f"{CELL} a", "20", "#cal td:nth-child(1) a", "the days", **call)
        assert best == "#cal td:nth-child(1) a"


ORDERS = "<table id='orders'>{}</table>".format(
    "".join(
        f"<tr id='order-{n}'><td>{n}</td><td>{who}</td><td>{link}</td></tr>"
        for n, who, link in [(71, "Smith", ""), (72, "Jones", "<a href='#'>Edit</a>")]
    )
)


@pytest.mark.parametrize(
    "candidate",
    ["#order-72 td:nth-child(3) a", "tr:has-text('Jones') td:nth-child(3) a"],
    ids=["the id of the row", "the words of the row"],
)
async def test_a_place_in_a_row_that_the_address_names_stays(candidate):
    """The row is named: the text alone would lose it, and find two once Smith has an Edit too."""
    async with open_page(ORDERS) as page:
        assert (
            await _call(page, "#order-72 a", "Edit", candidate, "Edit link of Jones") == candidate
        )

"""The one search by words (locators/pointed_address.py ``worded_address``) through the real finder on real
Chromium: for a call whose pointed element does not show the words, the one visible element that does.
A wait and a read may use it; a click still has to land on the element the agent pointed at.

It took the place of the text-first list, the search by the description and the role searches (26 Dec 2026).

    pytest tests/test_locators/test_worded_address_live.py -m fixture
"""

import asyncio
import logging
from unittest.mock import patch

import pytest

from browser_service.locators import pointed_identity
from tests.test_locators.test_pointed_address_live import NUMBER, POINT, ROWS, ship

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

ELSEWHERE = "<p id=far style='margin-top:300px'>Unrelated</p>"


async def wait(html, words, at="#far", by=POINT, **more):
    """A wait whose point is on ``at``, another element than the one with the words."""
    result, _ = await ship(
        html + ELSEWHERE, at, words, action="get_text", by=by, locate_only=True, **more
    )
    return result.get("best_locator"), result.get("error") or ""


# --- a wait finds what shows the words ---


@pytest.mark.parametrize("by", [POINT, NUMBER])
@pytest.mark.parametrize(
    "html, words, want",
    [
        ("<div class=toast>Order saved</div>", "Order saved", 'text="Order saved"'),
        ("<button>Pay <b>now</b></button>", "now", 'text="now"'),
        (
            "<p style='display:none'>Saved</p><p>Saved</p>",
            "Saved",
            'text="Saved" >> visible=true',
        ),
        ("<img alt=Logo width=20 height=20>", "Logo", '[alt="Logo"]'),
        ("<input placeholder='Search shoes'>", "Search shoes", '[placeholder="Search shoes"]'),
        ("<button aria-label=Close>×</button>", "Close", '[aria-label="Close"]'),
    ],
    ids=["a-text", "a-part", "a-hidden-copy", "a-picture", "a-hint", "a-label"],
)
async def test_a_wait_finds_the_one_that_shows_the_words(html, words, want, by):
    assert (await wait(html, words, by=by))[0] == want


async def test_a_wait_finds_a_long_text_cut_short():
    long = "Your order was sent to the address you gave us and will arrive soon"
    found, _ = await wait(f"<p class=msg>{long}</p>", long[:40])
    assert found and "Your order was sent" in found


@pytest.mark.parametrize(
    "html, words",
    [
        ("<a href=/a>Page 20</a>", "Page 2"),
        ("<p>Order saved yesterday</p>", "Order saved"),
        ("<p style='display:none'>Saved</p>", "Saved"),
        ("<p>saved</p>", "Failed"),
    ],
    ids=["a-longer-number", "a-longer-text", "hidden", "not-there"],
)
async def test_words_that_nothing_shows_find_nothing(html, words):
    found, error = await wait(html, words)
    assert found is None
    assert "Semantic mismatch" in error


async def test_several_that_show_the_words_are_named_not_guessed():
    found, error = await wait("<p>Read more</p>" * 3, "Read more")
    assert found is None
    assert "it matches 3. Send the one you mean" in error


async def test_several_and_one_in_the_named_row():
    found, _ = await wait(ROWS, "Edit", row_anchor_text="Bob")
    assert found == 'tr:has-text("Bob") >> text="Edit"'


async def test_a_point_on_empty_page_hears_that_the_words_stand_twice():
    """Not "empty space": the agent without a picture guesses the point, and cannot do better."""
    found, error = await wait(
        "<p>Read more</p>" * 2 + "<style>#far{width:9px}</style>", "Read more"
    )
    assert found is None and "it matches 2. Send the one you mean" in error
    result, _ = await ship(
        "<p>Read more</p>" * 2, "body", "Read more", "get_text", POINT, locate_only=True
    )
    assert "it matches 2. Send the one you mean" in result["error"]


async def test_a_read_at_an_empty_place_is_never_the_whole_page():
    html = "<style>body{height:800px}</style><p>Order placed</p>"
    result, _ = await ship(html, "body", "Order placed", "get_text", POINT)
    assert result.get("best_locator") not in ("body", "html", "css=body", "css=html")
    assert not result["found"]


# --- a click has to land on what the agent pointed at ---


ICONS = {
    "svg": "<svg width=20 height=20><circle cx=10 cy=10 r=8></circle></svg>",
    "i": "<i style='display:inline-block;width:20px;height:20px'></i>",
    "text": "<i>x</i>",
}


@pytest.mark.parametrize("own", [None, 'text="Inbox"'], ids=["words", "own-locator"])
@pytest.mark.parametrize("icon", ICONS)
async def test_the_icon_of_a_button_is_that_button(icon, own):
    """The text beside a close button is not what the icon in it belongs to, whoever wrote the address."""
    html = f"<ul><li><span>Inbox</span><button id=x>{ICONS[icon]}</button></li></ul>"
    more = {"candidate_locator": own} if own else {}
    for by in (POINT, NUMBER):
        result, _ = await ship(html, "#x > *", "Inbox", by=by, **more)
        assert not result["found"], (by, result["best_locator"])


async def test_an_icon_costs_no_waiting():
    html = f"<ul><li><span>Inbox</span><button id=x>{ICONS['svg']}</button></li></ul>"
    with patch.object(pointed_identity, "XPATH_TIMEOUT_MS", 60_000):  # one wait would end the test
        result, _ = await asyncio.wait_for(ship(html, "circle", "Inbox"), 30)
    assert not result["found"]


@pytest.mark.parametrize("by", [POINT, NUMBER])
async def test_a_click_never_goes_to_the_words_elsewhere(by):
    html = "<button id=no>Cancel</button><button style='margin-left:200px'>Save</button>"
    result, _ = await ship(html, "#no", "Save", by=by)
    assert not result["found"], result["best_locator"]


# --- a field is named by its label ---


@pytest.mark.parametrize(
    "html, action",
    [
        ("<h2>Country</h2><label>Country <select id=c><option>India</select></label>", "select"),
        (
            "<h2>Country</h2><label for=c>Country</label><select id=c><option>India</select>",
            "select",
        ),
        ("<h2>City</h2><label for=c>City</label><input id=c>", "input"),
    ],
    ids=["around", "for", "input"],
)
async def test_a_field_step_finds_the_field_of_the_label(html, action):
    words = "City" if action == "input" else "Country"
    result, same = await ship(html, "#c", words, action=action, by=POINT)
    assert same, result.get("error")


async def test_a_label_of_nothing_is_no_field():
    html = "<label>Country</label><input style='margin-top:200px'>"
    result, _ = await ship(html, "input", "Country", action="select", by=POINT)
    assert not result["found"], result["best_locator"]


@pytest.mark.parametrize("action", ["select", "input"])
async def test_a_field_step_never_gets_a_heading_that_shows_the_words(action):
    result, _ = await ship(
        "<h2 id=h>Country</h2><input>", "input", "Country", action=action, by=POINT
    )
    assert not result["found"], result["best_locator"]


# --- the row datum sent as the words (ASTPP gate q02, 2026-07-16) ---

ANCHOR = "4727985745"
GRID = "<table>%s</table>" % "".join(
    f"<tr><td>{n}</td><td><a href='#e{n}'>Edit</a></td></tr>"
    for n in ("4727985744", ANCHOR, "4727985746")
)
Q02 = {
    "description": f"Edit icon button inside the table row containing customer ID {ANCHOR}",
    "row_anchor_text": ANCHOR,
}


async def test_the_row_datum_as_words_ships_the_rows_control(caplog):
    with caplog.at_level(logging.INFO):
        result, same = await ship(
            GRID, "tr >> nth=1 >> a", ANCHOR, candidate_locator="a[title='Edit']", **Q02
        )
    assert same, result
    assert result["best_locator"].startswith(f'tr:has-text("{ANCHOR}") >> ')
    assert result["row_anchored"] is True
    assert "row-anchor-corrects-expected-text" in caplog.text


async def test_the_row_read_from_the_description_corrects_the_words_too():
    description = f"Edit action icon in the row containing {ANCHOR} in the customer data table"
    result, same = await ship(GRID, "tr >> nth=1 >> a", ANCHOR, description=description)
    assert same, result
    assert result["best_locator"].startswith(f'tr:has-text("{ANCHOR}") >> ')


async def test_a_row_address_of_a_nested_pair_is_stable():
    """An icon whose title stands on the link and on the span in it: the first of the pair is no guess."""
    rows = "".join(
        f"<tr><td>{n}</td><td><a href=# title=Edit><i title=Edit>e</i></a></td></tr>"
        for n in ("55514", "55515", "55516")
    )
    result, same = await ship(
        f"<table>{rows}</table>", "tr >> nth=2 >> a", "Edit", row_anchor_text="55516"
    )
    assert same, result
    assert result["best_locator"].startswith('tr:has-text("55516") >> ')
    assert result["stability"] == "stable"

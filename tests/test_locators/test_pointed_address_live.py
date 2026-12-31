"""The one builder (locators/pointed_address.py) through the real finder on real Chromium: the address is made
from the element the agent pointed at, names it by the best thing it has, and lands on it.

Many guards of the 18 coordinate strategies and of "role and name at the point" live here since 26 Dec 2026.

    pytest tests/test_locators/test_pointed_address_live.py -m fixture
"""

import logging

import pytest
from playwright.async_api import async_playwright

from browser_service.agent.actions import find_unique_locator_action
from browser_service.locators.click_target import ELEMENT_DATA_JS
from browser_service.locators.css_tokens import robot_safe
from browser_service.locators.pointed_address import _own_candidates, _shows_words, _text_at
from tests.test_locators.live_ship import NUMBER, POINT, ship

pytestmark = [pytest.mark.integration, pytest.mark.fixture]


async def address(*args, **kwargs):
    result, same = await ship(*args, **kwargs)
    assert result["found"], result.get("error")
    assert same, result["best_locator"]
    return result["best_locator"]


# --- what the element has of its own ---

ICON = "<svg width=20 height=20><circle cx=10 cy=10 r=8></circle></svg>"
# Three controls that show the same word; the first has one thing more.
OWN = {
    "data-qa": ("<button data-qa=save class=b>Open</button>", '[data-qa="save"]'),
    "title": ('<button title="Bob\'s cart" class=b>Open</button>', '[title="Bob\'s cart"]'),
    "both-quotes": ("""<button title='a "b"' class=b>Open</button>""", "[title='a \"b\"']"),
    "aria-label": ("<button aria-label='Open it' class=b>Open</button>", '[aria-label="Open it"]'),
    "digit-id": ("<button id=123 class=b>Open</button>", '[id="123"]'),
    "class-with-slash": ("<button class='w-1/2'>Open</button>", 'button[class~="w-1/2"]'),
    "link-target": ("<a href='/cart?from=1' class=b>Open</a>", 'a[href^="/cart"]'),
    "part-of-the-page": ("<a href='#bills' class=b>Open</a>", 'a[href="#bills"]'),
}


@pytest.mark.parametrize("by", [NUMBER, POINT])
@pytest.mark.parametrize("name", OWN)
async def test_what_the_element_alone_has_tells_it_from_its_like(name, by):
    html, want = OWN[name]
    html = f"<main>{html}<button class=b>Open</button><a href=/x class=b>Open</a></main>"
    assert await address(html, "main > :first-child", "Open", by=by) == want


@pytest.mark.parametrize("by", [NUMBER, POINT])
@pytest.mark.parametrize("hook", ["data-qa", "data-cy"])
@pytest.mark.parametrize("tag, action", [("button", "click"), ("input", "input")])
async def test_a_test_hook_names_an_icon_and_a_field_without_words(hook, tag, action, by):
    """bs #59: they shipped by their place in the page."""
    inner = "" if tag == "input" else f"{ICON}</button>"
    html = "".join(f"<{tag} {hook}={name} class=b>{inner}" for name in ("one", "two"))
    if by == NUMBER:
        assert await address(html, f"{tag} >> nth=1", None, action=action) == f'[{hook}="two"]'
    else:
        result, same = await ship(html, f"{tag} >> nth=1", None, action=action, by=by)
        assert not result["found"] or same  # a bare point names nothing: as before


async def test_a_test_hook_two_elements_share_is_not_taken():
    html = "".join(f"<button data-cy=save aria-label={n}>{ICON}</button>" for n in ("One", "Two"))
    assert await address(html, "button >> nth=1", None) == '[aria-label="Two"]'


async def test_a_picture_is_named_by_its_alt_text_and_so_is_the_link_around_it():
    html = "<img alt=Chart width=50 height=50><img alt=Logo width=50 height=50>"
    assert await address(html, "img >> nth=1", "Logo", by=POINT) == '[alt="Logo"]'
    links = "".join(
        f"<a href='#' class=c><img alt={a} width=50 height=50></a>" for a in ("Chart", "Logo")
    )
    assert await address(links, "a >> nth=1", "Logo") == 'role=link[name="Logo"]'


async def test_a_field_without_attributes_is_named_by_its_label():
    html = "<label>Email <input></label><label>City <input></label>"
    assert (
        await address(html, "input >> nth=1", "City", action="input") == 'role=textbox[name="City"]'
    )


async def test_a_page_number_is_named_as_the_button_it_is():
    html = "<button>1</button><button>2</button><button>Next</button>"
    assert await address(html, "button >> nth=1", "2") == 'role=button[name="2"]'


async def test_a_box_with_nothing_but_a_role_is_named_by_it():
    html = "<div>Menu</div><div role=alert>Saved</div><div>Foot</div>"
    got = await address(html, "div >> nth=1", "Saved", action="get_text", by=POINT)
    assert got == '[role="alert"]'


async def test_the_name_first_link_target_last():
    """The role goes with the name: a toast that shows the same words later does not move the address."""
    html = "<a href=/a class=c>Orders</a><a href=/b class=c>Invoices</a>"
    assert await address(html, "a >> nth=1", "Invoices") == 'role=link[name="Invoices"]'


async def test_buttons_alike_keep_their_words_before_a_path_from_the_top():
    """A banner that appears above moves /html[1]/body[1]/div[2]; the second "Delete" stays the second."""
    html = "".join(f"<div><p>{n}</p><button>Delete</button></div>" for n in ("First", "Second"))
    assert await address(html, "button >> nth=1", "Delete") == 'text="Delete" >> nth=1'


async def test_a_select_is_named_by_its_label_without_the_choices():
    html = "".join(
        f"<label>{n} <select><option>Red<option>Blue</select></label>" for n in ("Size", "Colour")
    )
    got = await address(html, "select >> nth=1", "Colour", action="select")
    assert got == 'role=combobox[name="Colour"]'


async def test_an_icon_font_glyph_is_no_part_of_the_name():
    """The menu of sidebar_parent_class_gate.html: 16 links alike, a glyph before each name."""
    html = "".join(
        f"<div class=m><a role=button class=l href=javascript:void(0)><i>\uf0c0</i><span>{n}</span></a></div>"
        for n in ("Accounts", "Rates", "Invoices")
    )
    assert await address(html, "a >> nth=2", "Invoices") == 'a:has-text("Invoices")'


async def test_a_generated_id_goes_behind_what_stays():
    html = "<button id=ext-gen2001>Refresh grid</button>"
    assert await address(html, "button") == 'role=button[name="Refresh grid"]'
    result, same = await ship(
        "<div id=ext-gen2001 style='width:20px;height:20px'></div>" * 1, "div"
    )
    assert same and result["stability"] != "stable"


async def test_a_hidden_copy_does_not_push_the_name_away():
    one = f"<button title=Close>{ICON}</button>"
    html = f"<div style='display:none'>{one}</div>{one}"
    assert await address(html, "button >> nth=1", "Close") == '[title="Close"] >> visible=true'


async def test_two_alike_keep_their_place_not_the_id_of_their_box():
    """The id of the box may be one item's (``product-2``): a newer item on top must not be another address."""
    html = "".join(
        f"<section id={i}><p>{n}</p><button>Delete</button></section>"
        for i, n in (("one", "First"), ("two", "Second"))
    )
    assert await address(html, "button >> nth=1", "Delete") == 'text="Delete" >> nth=1'


# --- where nothing else works: a shadow root ---


async def test_an_icon_in_a_shadow_root_is_named_by_its_place():
    html = """<x-bar></x-bar><script>customElements.define('x-bar', class extends HTMLElement {
      constructor() { super(); this.attachShadow({mode: 'open'}).innerHTML =
        `<div class=tools><button>%s</button><button>%s</button><button>%s</button></div>`; } })</script>""" % (
        (ICON,) * 3
    )
    result, same = await ship(html, "button >> nth=1")
    assert same, result
    assert result["best_locator"] == ".tools > button:nth-child(2)"


# --- the row the step names ---

ROWS = "<table><tbody>%s</tbody></table>" % "".join(
    f"<tr><td>{n}</td><td><button class=ic>Edit</button></td><td><button title=Drop>{ICON}</button></td></tr>"
    for n in ("Ann", "Bob", "Cy")
)


@pytest.mark.parametrize("by", [NUMBER, POINT])
@pytest.mark.parametrize("words", ["Edit", "Drop"], ids=["words", "icon"])
async def test_a_named_row_is_named_never_counted(words, by):
    locator = await address(
        ROWS,
        f"tr:has-text('Bob') button >> nth={['Edit', 'Drop'].index(words)}",
        words,
        by=by,
        row_anchor_text="Bob",
        description="the button in the row with 'Bob'",
    )
    assert locator.startswith('tr:has-text("Bob") >> ') and "nth" not in locator


async def test_a_name_that_fits_two_rows_keeps_the_pick_and_says_so():
    html = ROWS.replace("<td>Ann</td>", "<td>Bob</td>")
    result, same = await ship(
        html, "tr >> nth=1 >> button >> nth=0", "Edit", row_anchor_text="Bob", description="edit"
    )
    assert same
    assert result["row_anchor_ambiguous"] is True
    assert result["best_locator"].startswith('tr:has-text("Bob") >> ')


@pytest.mark.parametrize("by", [NUMBER, POINT])
async def test_another_row_than_the_step_names_never_ships(by):
    result, _ = await ship(
        ROWS, "tr >> nth=2 >> button >> nth=0", "Edit", by=by, row_anchor_text="Bob"
    )
    assert not result["found"], result["best_locator"]


async def test_a_name_in_no_row_or_in_a_menu_refuses_nothing():
    menu = "<ul><li><a href=/bob>Bob</a></li></ul>"
    await address(menu + ROWS, "tr >> nth=2 >> button >> nth=0", "Edit", row_anchor_text="Zoe")
    cards = "<div class=card><p>Bob</p><button>Edit</button></div><div class=card><p>Cy</p></div>"
    await address(menu + cards, "button", "Edit", row_anchor_text="Bob")


async def test_the_name_in_a_menu_does_not_move_the_row_there():
    """The buttons of a card stand in a list of their own, without the name; the menu holds it."""
    menu = "<ul><li>Signed in as Bob Ray</li></ul>"
    cards = "".join(
        f"<div class=card><h3>{n}</h3><ul><li><button>Edit</button></li></ul></div>"
        for n in ("Bob <i>Ray</i>", "Cy")
    )
    await address(menu + cards, "button >> nth=0", "Edit", row_anchor_text="Bob Ray")


@pytest.mark.parametrize("words", ["Bob", None])
@pytest.mark.parametrize("role", ["listitem", "option", None])
async def test_a_group_is_the_list_the_pointed_item_is_in(role, words):
    tag = f"div role={role}" if role else "li"
    html = "<div>%s</div>" % "".join(f"<{tag}>{n}</{tag.split()[0]}>" for n in ("Ann", "Bob", "Cy"))
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page()
        await page.set_content(html)
        item = page.locator("div > * >> nth=1")
        box = await item.bounding_box()
        result = await find_unique_locator_action(
            x=box["x"] + 5,
            y=box["y"] + 5,
            element_id="elem_1",
            element_description="all people",
            expected_text=words,
            element_data=await item.evaluate(ELEMENT_DATA_JS),
            page=page,
            is_collection=True,
            action="get_text",
            pointed_by_index=True,
        )
        assert result["found"], result.get("error")
        assert await page.locator(result["best_locator"]).all_inner_texts() == ["Ann", "Bob", "Cy"]
        assert (result["count"], result["element_type"]) == (3, "collection")
        await browser.close()


# --- the words are compared, whole, with the pointed element ---

PAGES = "<nav>%s</nav>" % " ".join(f"<a href='#'>Page {i}</a>" for i in (1, 2, 20))


@pytest.mark.parametrize(
    "html, at, words",
    [
        (PAGES, "a >> nth=2", "Page 2"),
        (PAGES, "a >> nth=0", "Page 2"),
        ("<a href=/a>Save draft</a><a href=/b>Save</a>", "a >> nth=0", "Save"),
        ("<div id=box style='padding:40px'><p>Text</p><a href=/b>Save</a></div>", "a", "Text"),
    ],
    ids=["longer-number", "one-short-word", "longer-name", "a-neighbour"],
)
async def test_another_element_than_the_words_say_never_ships(html, at, words):
    result, same = await ship(html, at, words)
    assert not same, result


@pytest.mark.parametrize(
    "html, at, words",
    [
        ("<a href=/a>Save draft</a><a href=/b>Send</a>", "a >> nth=0", "Save"),
        ("<button>SAVE</button>", "button", "Save"),
        (
            "<button>Proceed to checkout now (3 items)</button><button>x</button>",
            "button >> nth=0",
            "Proceed to checkout n",
        ),
        (
            "<a href=/p><img alt=Shoe width=9 height=9><b>Nike Shoe</b> <i>$50</i></a><p>Nike Shoe</p>",
            "a",
            "Nike Shoe",
        ),
    ],
    ids=["part-of-the-name", "letter-case", "cut-short", "a-card-with-the-name-elsewhere"],
)
async def test_the_right_element_ships_when_the_words_are_not_all_it_shows(html, at, words):
    await address(html, at, words)


@pytest.mark.parametrize("by", [NUMBER, POINT])
@pytest.mark.parametrize("action", ["click", "get_text"])
@pytest.mark.parametrize("cell", [0, 1])
async def test_one_of_two_equal_cells_ships_when_pointed_at(cell, action, by):
    """p1-review: number plus the text "5" on a table with two "5" cells was not found; one character is
    never searched, but it can be compared."""
    html = (
        "<table><tbody><tr><td>A</td><td>5</td></tr><tr><td>B</td><td>5</td></tr></tbody></table>"
    )
    await address(html, f"tr >> nth={cell} >> td >> nth=1", "5", action=action, by=by)


async def test_a_control_that_cannot_do_the_step_is_not_shipped_as_one_that_can():
    result, _ = await ship("<button disabled>Send</button>", "button", "Send")
    assert result.get("action_fit") == "misfit" or not result["found"]


# --- a wait keeps the words, a read never holds them ---


@pytest.mark.parametrize("by", [NUMBER, POINT])
@pytest.mark.parametrize(
    "html, at, words, want",
    [
        ("<p class=s>Order shipped</p>", "p", "Order shipped", 'text="Order shipped"'),
        ("<p class=s>$10.50</p>", "p", "$10.50", 'text="$10.50"'),
        ("<p>Shipped</p><p>Shipped</p>", "p >> nth=1", "Shipped", 'text="Shipped" >> nth=1'),
    ],
    ids=["once", "a-price", "twice"],
)
async def test_a_wait_waits_for_the_words(html, at, words, want, by):
    got = await address(html, at, words, action="get_text", by=by, locate_only=True)
    assert got == want


async def test_a_wait_for_a_message_with_a_close_button_waits_for_its_words():
    html = "<div id=flash>You logged in <a href='#'>×</a></div>"
    got = await address(
        html, "div", "You logged in ×", action="get_text", by=POINT, locate_only=True
    )
    assert got == 'text="You logged in"'


async def test_a_wait_for_words_no_quotes_can_hold_never_searches_for_nothing():
    words = 'It\'s the "last" one'
    html = f"<p>Other</p><p>{words}</p>"
    got = await address(html, "p >> nth=1", words, action="get_text", locate_only=True)
    assert "text= " not in got and got != "text="


LONG = "Your order was sent to the address you gave us and will arrive within three working days, or later"


@pytest.mark.parametrize("wait", [True, False], ids=["wait", "read"])
async def test_a_long_text_cut_short_is_still_the_element(wait):
    html = f"<main><h1>Thanks</h1><p>{LONG} when it snows</p></main>"
    await address(html, "p", LONG, action="get_text", locate_only=wait)


async def test_a_box_that_begins_with_the_words_is_not_the_words():
    html = "<div class=product style='padding:60px'><h1>Logitech M650 Wireless Mouse</h1><p>In stock</p></div>"
    result, same = await ship(html, "div", "Logitech M650 Wireless Mouse", action="get_text")
    assert not result["found"] or result["best_locator"] != "div.product"


@pytest.mark.parametrize("by", [NUMBER, POINT])
async def test_a_read_never_gets_an_address_that_holds_what_it_reads(by):
    html = "<main><h1 title='Red shoe'>Red shoe</h1><h1>Blue shoe</h1></main>"
    assert "shoe" not in await address(html, "h1 >> nth=0", "Red shoe", action="get_text", by=by)


# --- in a frame ---


async def test_the_address_in_a_frame_carries_the_frame():
    inner = "<a href='#' class=c>One</a><a href='#' class=c>Two</a>"
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page()
        await page.set_content(f'<iframe id=f srcdoc="{inner}"></iframe>')
        link = page.frame_locator("#f").locator("a >> nth=1")
        box = await link.bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        result = await find_unique_locator_action(
            x=x,
            y=y,
            element_id="elem_1",
            element_description="two",
            expected_text="Two",
            element_data=None,
            page=page,
            iframe_context="#f",
            action="click",
        )
        await browser.close()
    assert result["best_locator"] == '#f >>> role=link[name="Two"]'


# --- a point alone, on one of several alike ---

FIG = "<div class=figure><img src=x alt='User Avatar' width=60 height=60><p style='display:none'>user%d</p></div>"
FIGS = "<div>" + "".join(FIG % i for i in (1, 2, 3)) + "</div>"
CARD = "<a href='#'><img src=x alt='Open the card' width=60 height=60></a>"
LONG = "Delete this very long entry of this list for good"


NAMED = {
    "picture": (FIGS, "img >> nth=1", "a picture", "User Avatar"),
    "picture-in-a-link": (f"<p>{CARD * 3}</p>", "a >> nth=1", "<a>", "Open the card"),
    "words": ("<button>Edit</button>" * 3, "button >> nth=1", "<button>", "Edit"),
    "label": (
        f"<button aria-label=Drop>{ICON}</button>" * 3,
        "button >> nth=1",
        "<button>",
        "Drop",
    ),
    "long": (f"<button>{LONG}</button><br>" * 3, "button >> nth=1", "<button>", LONG[:40]),
    "field": ("<label>Town <input value=typed></label>" * 3, "input >> nth=1", "<input>", "Town"),
    "placeholder": ("<input placeholder=Town>" * 3, "input >> nth=1", "<input>", "Town"),
}


@pytest.mark.parametrize(
    "case, action", [(c, a) for c in NAMED for a in ("hover", "click")] + [("picture", "get_text")]
)
async def test_a_refused_point_says_what_it_hit_and_the_name_ships_it(case, action):
    html, at, kind, name = NAMED[case]
    more = {"action": action, "by": POINT, "locate_only": action == "get_text"}
    result, _ = await ship(html, at, **more)
    assert not result["found"]
    assert f"the point hits {kind} named {name!r}" in result["error"]
    assert f"send expected_text={name!r}" in result["error"] and "typed" not in result["error"]
    result, same = await ship(html, at, name, **more)
    assert result["found"] and same, result.get("error") or result["best_locator"]


@pytest.mark.parametrize(
    "one",
    [
        "<img src=x width=60 height=60>",
        f"<button>{ICON}</button>",
        "<div contenteditable aria-label=hush-7 style='height:30px' nlrf-secret>hush-7</div>",
        "<input type=password aria-label=hush-7 value=hush-7>",
        "<div onclick=1 title=hush-7 style='padding-bottom:99px'>Key <b nlrf-secret>hush-7</b></div>",
        f"<div>{'word ' * 21}</div>",
        f"<div style='padding-bottom:99px'>{'word ' * 21}<img src=x alt=Logo width=9 height=9></div>",
    ],
    ids=[
        "picture",
        "icon",
        "marked",
        "password",
        "box-around-a-marked",
        "a-whole-paragraph",
        "text-and-logo",
    ],
)
async def test_a_refused_point_on_what_has_no_name_asks_for_no_number_it_may_lack(one, caplog):
    caplog.set_level(logging.DEBUG)
    result, _ = await ship(f"<main>{one * 3}</main>", "main > * >> nth=1", action="hover", by=POINT)
    assert not result["found"]
    assert (
        "its element_index if it shows one, else its exact text or a candidate_locator"
        in (result["error"])
    )
    assert "named" not in result["error"]
    assert "hush-7" not in str(result) and "hush-7" not in caplog.text


# --- a secret is never read, nor written ---


@pytest.mark.parametrize(
    "html, words",
    [
        ("<a href='/t/hush-7' title=Open nlrf-secret>hush-7</a><a href=/x>x</a>", "Open"),
        (
            "<button class=c>Send <b nlrf-secret>hush-7</b></button><button class=c>x</button>",
            "Send",
        ),
        ("<label>Pin <b nlrf-secret>hush-7</b><input></label><input>", "Pin"),
    ],
    ids=["the-link", "in-a-button", "in-the-label"],
)
async def test_a_marked_part_is_never_repeated(html, words, caplog):
    caplog.set_level(logging.DEBUG)
    result, same = await ship(html, "a, button, input >> nth=0", words, by=POINT)
    assert same, result
    assert "hush-7" not in str(result) and "hush-7" not in caplog.text


@pytest.mark.parametrize("words", [None, "Nope"])
@pytest.mark.parametrize("by", [NUMBER, POINT])
@pytest.mark.parametrize(
    "html, at",
    [
        ("<div contenteditable nlrf-secret>hush-7 <b nlrf-secret>hush-8</b></div>", "div"),
        ("<div contenteditable nlrf-secret><p>hush-7 <b nlrf-secret>hush-8</b></p></div>", "p"),
    ],
    ids=["marked", "inside-a-marked"],
)
async def test_a_marked_editor_that_holds_a_marked_field(html, at, by, words, caplog):
    """Its other text is a typed secret too: only a box that is not marked itself shows the rest of its text."""
    caplog.set_level(logging.DEBUG)
    result, _ = await ship(html, at, words, by=by)
    assert "hush" not in str(result) and "hush" not in caplog.text


@pytest.mark.parametrize("words", [None, "Nope"])
@pytest.mark.parametrize(
    "label",
    [
        "<label for=ext-gen2001 nlrf-secret>hush-7</label>",
        "<div nlrf-secret><label for=ext-gen2001>hush-7</label></div>",
    ],
    ids=["the-label", "around-the-label"],
)
async def test_a_marked_label_names_no_field(label, words, caplog):
    """The field has nothing else: a changing id, and the label nobody may read."""
    caplog.set_level(logging.DEBUG)
    html = f"{label}<input id=ext-gen2001><input>"
    result, _ = await ship(html, "input >> nth=0", words, by=POINT if words else NUMBER)
    assert "hush-7" not in str(result) and "hush-7" not in caplog.text


# --- no browser needed ---


def _facts(**attrs):
    data = {k: "" for k in ("id", "name", "ariaLabel", "placeholder", "role", "href", "className")}
    data |= {"tagName": "a", "dataTestId": "", "parentClassName": "", "type": ""}
    own = {"texts": [""] * 7, "labels": [], "name": "", "picture": "", "type": "", "control": True}
    own |= {"attrs": [], "inside": False, "elsewhere": False}
    return {**own, **{k: v for k, v in attrs.items() if k in own}} | {
        "data": {**data, **{k: v for k, v in attrs.items() if k in data and k not in own}}
    }


HARD = [
    "a\\b",
    "a  b",
    "${x}",
    "it's",
    'say "x"',
    "both ' and \"",
    "tab\there",
    "-side",
    "50%",
    "a[0]=1",
]


@pytest.mark.parametrize("value", HARD)
def test_every_address_is_one_robot_leaves_alone(value):
    shapes = [
        _facts(name=value, texts=[value] + [""] * 6),
        _facts(labels=[value], role="textbox"),
        _facts(attrs=[["title", value], ["data-qa", value]], href=value, id=value),
    ]
    for facts in shapes:
        locators = [c[1] for c in _own_candidates(facts, value)]
        assert all(robot_safe(locator) for locator in locators), locators


def test_words_that_are_only_signs_are_compared_as_they_stand():
    assert _shows_words(_facts(texts=["+"] + [""] * 6), "+")
    assert not _shows_words(_facts(texts=["-"] + [""] * 6), "+")


async def test_texts_that_change_places_are_not_mixed_up():
    """The page moves its cells all the time: the text at the point is the one that lies there."""
    cell = "<div class=c style='position:absolute;left:{}px;width:90px;height:40px'><i style=pointer-events:none>9.99</i></div>"
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        try:
            page = await browser.new_page()
            await page.set_content(f"<div id=all>{cell.format(0)}{cell.format(300)}</div>")
            await page.evaluate("() => { setInterval(() => all.append(all.firstElementChild), 1) }")
            for _ in range(20):
                at = await _text_at(page, page, None, "9.99", (310, 15))
                assert (await at.bounding_box())["x"] >= 300
        finally:
            await browser.close()

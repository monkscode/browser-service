"""The agent's number against its own point (plan 2026-12-23, E2), on real Chromium.

A model reads the wrong small number and points at the right element with the right words (d02, d21): the
number always won, so every try failed. The point wins only when the element under it shows exactly the
text, the numbered one does not, neither holds the other, the numbered one has text of its own and is no
field, no row is named, and the pointed one is a control or the numbered one is none. When both show the
text (two "Buy now" buttons, d05) nobody can say which one is meant: the call is refused and names both.
Everything else stays with the number, as before: also a call whose model had no picture (vision "auto",
before the first failed call) or whose numbered element lies outside it, because that point is a guess.

``verdict`` tests ask the rule itself, one per condition: each fails when its condition is taken out. The
others go through the registered action and the full cascade.

    pytest tests/test_agent/test_index_against_point_live.py -m fixture
"""

import functools
from copy import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from browser_service.agent import actions
from browser_service.config import config
from browser_service.locators.pointed_identity import index_or_point
from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

STYLE = "<style>*{box-sizing:border-box} .b{display:inline-block;width:160px;height:40px}</style>"
CALENDAR = "<table><tr>%s</tr></table>" % "".join(
    f"<td style='width:60px;height:40px' id=d{n}><a href='#{n}'>{n}</a></td>" for n in (17, 18, 19)
)
KEYS = "".join(f"<span class=b id=k{n}>{n}</span>" for n in (5, 8))
SHOP = (
    "<div class=card id=c1><h3>Blue shirt</h3><button class='b buy'>Buy now</button></div>"
    "<div class=card id=c2><h3>Red shirt</h3><button class='b buy'>Buy now</button></div>"
)
LABELLED_LIST = (
    "<label class=b id=p>Country</label><button class=b id=a aria-haspopup=listbox>Select…</button>"
)
# d13: the button says more than the text the agent sends, a menu link says exactly that
CONVERT = (
    "<nav><a class=b id=menu href='#convert'>Convert</a></nav>"
    "<input id=n value=10><button class=b id=go>Convert (Enter)</button>"
)
CARDS = "".join(
    f"<div class=card><h3>Shirt {n}</h3><button class=b id=add-{n}>Add to cart</button></div>"
    for n in range(1, 7)
)
CELLS = "<table>%s</table>" % "".join(
    f"<tr><td>Order {n}</td><td id=q{n}>10</td></tr>" for n in range(1, 5)
)


async def _verdict(html, indexed, pointed, text):
    """The rule for one page: ``indexed`` a selector, ``pointed`` the selector the point hits."""
    async with open_page(STYLE + html) as page:
        box = await page.locator(pointed).first.bounding_box()
        hit = await page.evaluate_handle(
            "([x, y]) => document.elementFromPoint(x, y)",
            [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2],
        )
        node = await page.locator(indexed).first.element_handle()
        return await index_or_point(node, hit.as_element(), text)


# --- the point wins --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "html, indexed, pointed, text",
    [
        (CALENDAR, "#d17 a", "#d18 a", "18"),
        (KEYS, "#k8", "#k5", "5"),
        (
            "<button class=b id=a>Cancel</button><button class=b id=p><svg width=99 height=30></svg>"
            "<i>Save</i></button>",
            "#a",
            "#p svg",
            "Save",
        ),
        (
            "<button class=b id=a>Pay</button><button class=b id=p>SAVE&nbsp;AS</button>",
            "#a",
            "#p",
            "Save as",
        ),
        (
            "<button class=b id=a>Save all</button><button class=b id=p>Save</button>",
            "#a",
            "#p",
            "Save",
        ),
        ("<p id=a>Pay now or later</p><a class=b id=p href='#'>Pay now</a>", "#a", "#p", "Pay now"),
        ("<p id=a>Name</p><input class=b id=p placeholder='Your name'>", "#a", "#p", "Your name"),
        (
            "<input type=submit class=b id=a value=Delete><input type=submit class=b id=p value=Save>",
            "#a",
            "#p",
            "Save",
        ),
        (
            "<button class=b id=a>Pay</button><button class=b id=p disabled>Save</button>",
            "#a",
            "#p",
            "Save",
        ),
        (
            "<button class=b id=a>Pay</button><ul style='position:absolute;top:0;left:0;margin:0;background:#fff'>"
            "<li class=b id=p role=menuitem>Export</li></ul>",
            "#a",
            "#p",
            "Export",
        ),
        ("<p id=a hidden>Pay</p><button class=b id=p>Save</button>", "#a", "#p", "Save"),
        (
            "<label class=b id=a><input type=radio name=s hidden>Small</label>"
            "<label class=b id=p><input type=radio name=s hidden>Medium</label>",
            "#a",
            "#p",
            "Medium",
        ),
        (
            "<p id=a>Sizes</p><label class=b id=p><input type=radio>Medium</label>",
            "#a",
            "#p",
            "Medium",
        ),
    ],
    ids=[
        "calendar-day",
        "plain-keys",
        "icon-in-the-button",
        "case-and-fixed-space",
        "the-number-holds-more",
        "text-and-link",
        "a-field-under-the-point",
        "submit-inputs",
        "disabled",
        "open-menu-over-the-number",
        "hidden-number",
        "two-label-choices",
        "text-and-label-choice",
    ],
)
async def test_the_point_wins(html, indexed, pointed, text):
    assert await _verdict(html, indexed, pointed, text) == "point"


# --- one condition missing: the number stands ------------------------------------------------------


@pytest.mark.parametrize(
    "html, indexed, pointed, text",
    [
        # the element under the point does not show exactly the text
        (
            "<button class=b id=a>Pay</button><button class=b id=p>Save all</button>",
            "#a",
            "#p",
            "Save",
        ),
        (
            "<button class=b id=a>Pay</button><button class=b id=p>Cancel</button>",
            "#a",
            "#p",
            "Save",
        ),
        ("<button class=b id=a>Pay</button><button class=b id=p></button>", "#a", "#p", "Save"),
        ("<button class=b id=a>Pay</button><button class=b id=p></button>", "#a", "#p", " "),
        # one holds the other
        ("<div id=a>Blue shirt <button class=b id=p>Buy now</button></div>", "#a", "#p", "Buy now"),
        (
            "<button id=p style='width:300px;height:40px;text-align:left'>Save <i id=a>as draft</i></button>",
            "#a",
            "#p",
            "Save as draft",
        ),
        (
            "<button class=b><svg id=p width=60 height=30></svg><i id=a>Save</i></button>",
            "#a",
            "#p",
            "Save",
        ),
        # the numbered one shows no text of its own: an icon in the row the text names
        (
            "<button class=b id=a><svg></svg></button><a class=b id=p href='#'>Amit</a>",
            "#a",
            "#p",
            "Amit",
        ),
        (
            "<button class=b id=a title=Edit></button><a class=b id=p href='#'>Amit</a>",
            "#a",
            "#p",
            "Amit",
        ),
        # the numbered one is a field, and the text is its label
        (
            "<label class=b id=p>Country</label><select class=b id=a><option>India</select>",
            "#a",
            "#p",
            "Country",
        ),
        (
            "<label class=b id=p>Notes</label><div class=b id=a contenteditable>Hello</div>",
            "#a",
            "#p",
            "Notes",
        ),
        (
            "<label class=b id=p>City</label><div class=b id=a role=combobox>Delhi</div>",
            "#a",
            "#p",
            "City",
        ),
        (
            "<label class=b id=p>Notes</label><textarea class=b id=a>Hello</textarea>",
            "#a",
            "#p",
            "Notes",
        ),
        # a caption beside the control the number names
        (
            "<button class=b id=a><i>shopping_cart</i></button><b class=b id=p>Cart</b>",
            "#a",
            "#p",
            "Cart",
        ),
        (
            "<h2 class=b id=p>Checkout</h2><button class=b id=a>Continue to checkout</button>",
            "#a",
            "#p",
            "Checkout",
        ),
        (
            "<b class=b id=p>Orders</b><a class=b id=a href='#'>View all orders</a>",
            "#a",
            "#p",
            "Orders",
        ),
        (
            "<h2 class=b id=p>Checkout</h2><button class=b id=a>Checkout</button>",
            "#a",
            "#p",
            "Checkout",
        ),
        (
            "<button class=b id=a>Pay</button><button class=b id=p>Save</button>"
            "<div style='position:fixed;inset:0'></div>",
            "#a",
            "#p",
            "Save",
        ),
        (
            "<label class=b id=p>Password</label><input type=password class=b id=a value=x>",
            "#a",
            "#p",
            "Password",
        ),
        # a <label> beside another kind of control is a caption too
        (LABELLED_LIST, "#a", "#p", "Country"),
        (
            "<label class=b id=p>Dark mode</label><button class=b id=a aria-pressed=false>Off</button>",
            "#a",
            "#p",
            "Dark mode",
        ),
    ],
    ids=[
        "holds-more-than-the-text",
        "other-text",
        "no-text",
        "blank-text-sent",
        "number-is-the-parent",
        "number-is-the-child",
        "number-inside-the-pointed-control",
        "icon-number",
        "icon-number-with-a-tooltip",
        "select",
        "editor",
        "aria-field",
        "textarea",
        "cart-caption",
        "heading",
        "orders-caption",
        "heading-with-the-same-text",
        "covered-point",
        "password-field",
        "label-beside-a-list-button",
        "label-beside-a-toggle-button",
    ],
)
async def test_the_number_stands(html, indexed, pointed, text):
    assert await _verdict(html, indexed, pointed, text) is None


async def test_an_element_replaced_in_between_is_not_judged():
    """It raises, and the caller keeps the number (test_a_page_that_cannot_be_read...)."""
    async with open_page("<button id=a>Pay</button><button id=p>Save</button>") as page:
        old, hit = [await page.locator(s).element_handle() for s in ("#a", "#p")]
        await page.evaluate("() => document.querySelector('#a').replaceWith('Pay')")
        with pytest.raises(Exception, match="detached"):
            await index_or_point(old, hit, "Save")


async def test_an_open_shadow_root_stays_with_the_number():
    html = (
        "<button class=b id=a>Pay</button><div id=host></div><script>document.querySelector('#host')"
        ".attachShadow({mode:'open'}).innerHTML = '<button id=p>Save</button>'</script>"
    )
    async with open_page(html) as page:
        light, inner = page.locator("#a"), page.locator("#host #p")
        light, inner = await light.element_handle(), await inner.element_handle()
        assert await index_or_point(light, inner, "Save") is None
        assert await index_or_point(inner, light, "Pay") is None


# --- both show the text ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "html, indexed, pointed, text",
    [
        (SHOP, "#c1 button", "#c2 button", "Buy now"),
        (
            "<button class=b id=a>SAVE</button><button class=b id=p>Save</button>",
            "#a",
            "#p",
            "Save",
        ),
        (
            "<input type=submit class=b id=a value=Buy><input type=submit class=b id=p value=Buy>",
            "#a",
            "#p",
            "Buy",
        ),
        ("<table><tr><td id=a>10</td><td id=p>10</td></tr></table>", "#a", "#p", "10"),
    ],
    ids=["two-buttons", "case-only", "submit-inputs", "two-cells"],
)
async def test_two_equal_ones_cannot_be_told_apart(html, indexed, pointed, text):
    assert await _verdict(html, indexed, pointed, text) == "both"


# --- through the registered action -----------------------------------------------------------------


def _step(action="click", description="the element", **more):
    return [{"id": "elem_1", "action": action, "description": description, **more}]


PICTURE, NO_PICTURE = SimpleNamespace(use_vision=True), SimpleNamespace(use_vision="auto")


async def _call(page, elements, index, at, settings=PICTURE, **params):
    """One call. (its result, what the finder was asked or None, the ids that were clicked)"""
    asked, real = [], actions.find_unique_locator_action

    @functools.wraps(real)
    async def spy(**kwargs):
        asked.append(kwargs)
        return await real(**kwargs)

    await page.evaluate("""() => {
        if (!window.hits) addEventListener('click', (e) => hits.push(e.target.closest('[id]').id), true);
        window.hits = [];
    }""")
    with patch.object(actions, "find_unique_locator_action", new=spy):
        service = Service(page, elements, index=index)
        service.agent.settings = settings and copy(settings)  # a failed call switches it to on
        result = await service.call(at, **params)
    return result, asked[0] if asked else None, await page.evaluate("() => window.hits")


@pytest.mark.parametrize(
    "html, index, at, text, wanted",
    [
        (CALENDAR, {17: "#d17 a", 18: "#d18 a", 19: "#d19 a"}, "#d18 a", "18", "d18"),
        (KEYS, {17: "#k8", 18: "#k5"}, "#k5", "5", "k5"),
        (KEYS, {17: "#k8"}, "#k5", "5", "k5"),  # the pointed one shows no number at all
        (
            "<table><tr id=r1><td>Amit</td></tr><tr id=r2><td>Bina</td></tr></table>",
            {17: "#r1", 18: "#r2"},
            "#r2 td",
            "Bina",
            "r2",
        ),
    ],
    ids=["calendar-day", "calculator-key", "without-a-number", "table-row"],
)
async def test_the_pointed_element_is_found_and_clicked(html, index, at, text, wanted):
    async with open_page(STYLE + html) as page:
        result, asked, clicked = await _call(
            page, _step(), index, at, element_index=17, expected_text=text
        )
        assert asked["pointed_by_index"] is False
        assert clicked == [wanted]  # never the numbered one, not by browser-use's event either
        assert await page.locator(shipped(result)).evaluate("e => e.closest('[id]').id") == wanted


async def test_a_read_of_the_pointed_element():
    html = "<p id=a class=label>Total</p><p id=p class=total>12.00</p>"
    async with open_page(html) as page:
        result, asked, _ = await _call(
            page,
            _step("get_text"),
            {3: "#a", 4: "#p"},
            "#p",
            element_index=3,
            expected_text="12.00",
        )
        assert asked["pointed_by_index"] is False
        assert await page.locator(shipped(result)).inner_text() == "12.00"


async def test_inside_a_frame():
    frame = "<style>iframe{width:700px;height:300px;border:0;margin:40px}</style>" + (
        f'<iframe id=app srcdoc="{CALENDAR}"></iframe>'
    )
    index = {1: "iframe", 17: "iframe >>> #d17 a", 18: "iframe >>> #d18 a"}
    async with open_page(frame) as page:
        result, asked, _ = await _call(
            page,
            _step("get_text"),  # a click on "#18" leaves a srcdoc page
            index,
            "iframe >>> #d18 a",
            element_index=17,
            expected_text="18",
        )
        assert asked["pointed_by_index"] is False
        hop, inner = shipped(result).split(" >>> ")
        assert await page.frame_locator(hop).locator(inner).inner_text() == "18"


async def test_a_point_in_a_frame_never_beats_a_number_outside_it():
    """Nor the other way round. A path read in the other document names another element there."""
    html = (
        "<style>iframe{width:300px;height:200px}</style><button id=a>Pay</button><button>Zoom</button>"
        "<iframe id=app srcdoc='<button>Print</button><button id=p>Save</button>'></iframe>"
    )
    index = {1: "iframe", 2: "#a", 3: "iframe >>> #p"}
    async with open_page(html) as page:
        for number, at, text in ((2, "iframe >>> #p", "Save"), (3, "#a", "Pay")):
            _, asked, _ = await _call(
                page, _step(), index, at, element_index=number, expected_text=text
            )
            assert asked["pointed_by_index"] is True


@pytest.mark.parametrize(
    "elements, params",
    [
        (_step(), {"row_anchor_text": "Amit"}),
        (_step(description="the number in the row containing 'Amit'"), {}),
        (_step(), {"is_collection": True}),
        (_step("get_text", group=True), {}),
        (_step("get_text", description="all rows of the day table"), {}),  # an older NLRF: no mark
        (_step(), {"expected_text": None}),
    ],
    ids=["row-named", "row-in-the-words", "collection", "group", "group-by-its-words", "no-text"],
)
async def test_a_row_a_group_or_no_text_stays_with_the_number(elements, params):
    index = {17: "#d17 a", 18: "#d18 a"}
    async with open_page(CALENDAR) as page:
        _, asked, _ = await _call(
            page,
            elements,
            index,
            "#d18 a",
            **{"element_index": 17, "expected_text": "18", **params},
        )
        assert asked["pointed_by_index"] is True
        assert asked["element_data"]["textContent"] == "17"


async def test_the_legacy_cascade_stays_with_the_number():
    async with open_page(CALENDAR) as page:
        with patch.object(config.locator, "enable_action_fit", False):
            _, asked, _ = await _call(
                page, _step(), {17: "#d17 a"}, "#d18 a", element_index=17, expected_text="18"
            )
        assert asked["pointed_by_index"] is True


async def test_two_equal_buttons_are_refused_and_both_named(caplog):
    index = {10: "#c1 button", 12: "#c2 button"}
    async with open_page(STYLE + SHOP) as page:
        call = functools.partial(_call, page, _step(description="Buy now of the red shirt"), index)
        with caplog.at_level("INFO"):
            result, asked, clicked = await call(
                "#c2 button", element_index=10, expected_text="Buy now"
            )
        assert not found(result) and clicked == []
        assert asked is None  # nothing is searched
        assert result.extracted_content == (
            "Element [10] is <button> showing 'Buy now'. It gave no locator for 'elem_1': your point is "
            "on another element with the same text, [12] <button>. If you mean [10], point at its own "
            "centre. If it is not the element you mean, leave element_index out: send the right "
            "element's centre on the screenshot and its exact visible text."
        )
        assert result.metadata["error_type"] == "IndexAndPointDiffer"
        assert result.metadata["include_screenshot"] is True
        assert "(signal: index-and-point-equal-text)" in caplog.text

        # both ways out work: the number with its own point, and the point alone
        result, _, clicked = await call("#c1 button", element_index=10, expected_text="Buy now")
        assert found(result) and len(clicked) == 1
        result, _, clicked = await call("#c2 button", expected_text="Buy now")
        assert found(result) and clicked == ["c2"]


async def test_the_same_equal_call_again_and_again_closes_the_element():
    """d05: one model sent the same call seven times."""
    async with open_page(STYLE + SHOP) as page:
        service = Service(page, _step(), index={10: "#c1 button"})
        *_, second, third = [
            await service.call("#c2 button", element_index=10, expected_text="Buy now")
            for _ in range(3)
        ]
        assert "on another element with the same text" in second.extracted_content
        assert "was not found after 3 tries" in third.extracted_content and third.is_done


async def test_an_equal_one_without_a_number_is_named_by_the_point():
    async with open_page(STYLE + SHOP) as page:
        result, _, _ = await _call(
            page,
            _step(),
            {10: "#c1 button"},
            "#c2 button",
            element_index=10,
            expected_text="Buy now",
        )
        assert "on another element with the same text. If you mean [10]" in result.extracted_content


async def test_a_page_that_cannot_be_read_stays_with_the_number():
    broken = patch(
        "browser_service.agent.registration.index_or_point", side_effect=RuntimeError("gone")
    )
    async with open_page(CALENDAR) as page:
        with broken:
            _, asked, _ = await _call(
                page, _step(), {17: "#d17 a"}, "#d18 a", element_index=17, expected_text="18"
            )
        assert asked["pointed_by_index"] is True


async def test_a_label_beside_a_button_is_never_clicked_for_it():
    async with open_page(STYLE + LABELLED_LIST) as page:
        result, asked, clicked = await _call(
            page, _step(), {7: "#a"}, "#p", element_index=7, expected_text="Country"
        )
        assert asked["pointed_by_index"] is True
        assert "p" not in clicked and shipped(result) != "id=p"


# --- a point without a picture is a guess ----------------------------------------------------------


@pytest.mark.parametrize(
    "html, action, right, neighbour, text",
    [
        (CONVERT, "click", "go", "menu", "Convert"),
        (CARDS, "click", "add-1", "add-4", "Add to cart"),
        (CELLS, "get_text", "q1", "q3", "10"),
    ],
    ids=["a-link-with-the-short-text", "six-equal-cards", "equal-cells"],
)
async def test_the_number_stands_until_the_model_has_a_picture(
    html, action, right, neighbour, text
):
    index = {5: f"#{right}", 6: f"#{neighbour}"}
    async with open_page(STYLE + html) as page:
        call = functools.partial(
            _call, page, _step(action), index, f"#{neighbour}", element_index=5, expected_text=text
        )
        result, asked, clicked = await call(settings=NO_PICTURE)
        assert asked["pointed_by_index"] is True
        assert await page.locator(shipped(result)).get_attribute("id") == right
        assert clicked == ([right] if action == "click" else [])  # never the neighbour

        result, asked, clicked = await call(settings=PICTURE)  # now the point is evidence
        assert right not in clicked
        if html is CONVERT:
            assert asked["pointed_by_index"] is False and clicked == [neighbour]
        else:
            assert asked is None and result.metadata["error_type"] == "IndexAndPointDiffer"


@pytest.mark.parametrize(
    "settings", [PICTURE, None, SimpleNamespace()], ids=["on", "no-settings", "not-said"]
)
async def test_the_point_counts_unless_the_run_is_known_to_be_without_a_picture(settings):
    async with open_page(STYLE + SHOP) as page:
        _, asked, _ = await _call(
            page,
            _step(),
            {10: "#c1 button"},
            "#c2 button",
            settings=settings,
            element_index=10,
            expected_text="Buy now",
        )
        assert asked is None  # refused: both show the text


async def test_the_first_call_after_the_picture_was_switched_on_counts_the_point():
    async with open_page(STYLE + SHOP) as page:
        service = Service(page, _step(), index={10: "#c1 button"})
        service.agent.settings = copy(NO_PICTURE)
        assert not found(await service.call((900, 900), expected_text="Nowhere at all"))
        assert service.agent.settings.use_vision is True
        second = await service.call("#c2 button", element_index=10, expected_text="Buy now")
        assert second.metadata["error_type"] == "IndexAndPointDiffer"


@pytest.mark.parametrize(
    "place, ships",
    [
        ("top:1500px;left:0", True),
        ("top:0;left:2400px", True),
        ("top:0;left:-400px", False),
        ("top:-400px;left:0", False),
    ],
    ids=["below", "right", "left", "above"],
)
async def test_a_numbered_element_outside_the_picture_keeps_its_number(place, ships):
    """browser-use lists elements up to 1,000 px beyond the picture; nobody can point at one. Left of the
    page or above it the finder asks for a scroll, as before: a reply the agent can follow."""
    html = (
        "<a class=b id=near href='#n'>3</a><div style='position:absolute;%s'>"
        "<a class=b id=far href='#f'>3</a></div>" % place
    )
    async with open_page(STYLE + html) as page:
        result, asked, _ = await _call(
            page,
            _step("get_text"),
            {5: "#far", 6: "#near"},
            "#near",
            element_index=5,
            expected_text="3",
        )
        assert asked["pointed_by_index"] is True
        if ships:
            assert await page.locator(shipped(result)).get_attribute("id") == "far"
        else:
            assert "outside the visible page: scroll to it" in result.error


# --- a number that is not on the page is no number -------------------------------------------------


@pytest.mark.parametrize("number", [0, -1, "", " ", 99], ids=["0", "-1", "empty", "blank", "stale"])
async def test_a_number_that_is_not_on_the_page_is_not_given(number):
    index = {17: "#d17 a", 18: "#d18 a"}
    async with open_page(CALENDAR) as page:
        _, sent, _ = await _call(
            page, _step("get_text"), index, "#d18 a", element_index=number, expected_text="18"
        )
        _, without, _ = await _call(page, _step("get_text"), index, "#d18 a", expected_text="18")
    for call in (sent, without):
        assert call.pop("page") and call.pop("browser_session")
    assert sent == without
    assert sent["pointed_by_index"] is False
    assert sent["pixel_point"] is not None  # the second reading of an index-less point

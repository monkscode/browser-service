"""Proven on real Chromium (point-then-prove D2): a performed step's locator lands on the target.

``proven`` strips the frame hop, counts the locator in the frame, and accepts one match that is the
target itself (``same``), the nearest control at or above it (``control-above``), or the only
control of its kind beside it (``only-control``: a label and its control, or the one control of
its tag / type / role in a common ancestor at most 3 levels above both). A collection is proven
when the target is a match or holds one. The target is built the way the gate builds it
(``pointed_target``). The second search after a refusal runs through the real action. Inline HTML,
1280x900.
"""

import logging

import pytest
from playwright.async_api import async_playwright

from browser_service.agent.actions import find_unique_locator_action
from browser_service.locators.click_target import ELEMENT_DATA_JS
from browser_service.locators.frame_locator import strip_frame
from browser_service.locators.handlers.checkbox import resolve_hidden_input_proxy
from browser_service.locators.pointed_identity import pointed_target, proven, text_belongs
from tests.test_locators.test_pointed_identity_fixtures import TODOMVC, _centre, _data

pytestmark = pytest.mark.integration

FRAME = 'iframe[id="f"]'
FIRST_TOGGLE = "li:first-child .toggle"


@pytest.fixture
async def page():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        ctx = await browser.new_context(viewport={"width": 1280, "height": 900})
        page_obj = await ctx.new_page()
        try:
            yield page_obj
        finally:
            await browser.close()


async def _judge(page, locator, point=None, *, frame=None, data=None, collection=False):
    """``proven`` for ``locator`` against the target the gate would build."""
    target = await pointed_target(page, frame, data, data is not None, point)
    assert target is not None, "the fixture's point or index must name an element"
    return await proven(page, frame, locator, target, collection)


async def _at(page, selector, frame=None):
    root = page.frame_locator(frame) if frame else page
    element = root.locator(selector)
    await element.wait_for()
    return await _centre(element)


async def _named(page, selector, name):
    """How a refusal names the element ``selector`` finds: ``name`` and its box centre."""
    x, y = await _at(page, selector)
    return f"{name} at ({round(x)}, {round(y)})"


async def test_sibling_label_checkbox_point_on_box(page):
    await page.set_content(TODOMVC)

    assert await _judge(page, FIRST_TOGGLE, await _at(page, FIRST_TOGGLE)) == (True, "same")


async def test_sibling_label_checkbox_point_on_label(page):
    """TodoMVC's <label> has no `for`: the checkbox is the only one in their div.view."""
    await page.set_content(TODOMVC)
    point = await _at(page, "li:first-child label")

    assert await _judge(page, FIRST_TOGGLE, point) == (True, "only-control")


async def test_wrapping_label(page):
    await page.set_content(
        '<div class="row"><label id="wrap" style="display:inline-block;padding:10px">'
        '<input id="remember" type="checkbox"> Remember me on this computer</label></div>'
    )
    box = await page.locator("#wrap").bounding_box()
    point = (box["x"] + box["width"] - 15, box["y"] + box["height"] / 2)  # the label's text

    assert await _judge(page, "#remember", point) == (True, "only-control")
    assert await _judge(page, "#wrap", await _at(page, "#remember")) == (True, "only-control")


async def test_label_for_control_far_away_proven(page):
    """A form with labels in their own column: no common ancestor within 3 levels."""
    await page.set_content(
        '<table><tr><td><label for="email" id="lab">Email</label></td></tr>'
        '<tr><td><div><div><div><input id="email"></div></div></div></td></tr></table>'
    )

    assert await _judge(page, "#email", await _at(page, "#lab")) == (True, "only-control")


async def test_app_root_candidate_refused(page):
    await page.set_content(TODOMVC)
    ok, reason = await _judge(page, "id=root", await _at(page, FIRST_TOGGLE))

    assert ok is False
    found = await _named(page, "#root", "<section id=root class=todoapp>")
    pointed = await _named(page, FIRST_TOGGLE, "<input type=checkbox class=toggle>")
    assert reason == f"finds {found}; the element you pointed at is {pointed}"


async def test_indexed_icon_tile_kept(page):
    await page.set_content(
        '<div class="grid">'
        + "".join(
            f'<div class="tile" id="t{i}" style="display:inline-block;width:80px;height:80px">'
            f"<span>{i}</span></div>"
            for i in range(1, 4)
        )
        + "</div>"
    )
    data = await _data(page.locator("#t2"))

    assert await _judge(page, ".tile >> nth=1", data=data) == (True, "same")


async def test_indexless_svg_hit_in_button_kept(page):
    await page.set_content(
        '<button id="del" style="padding:20px">'
        '<svg id="icon" width="40" height="40"><path d="M0 0H40V40H0z"></path></svg></button>'
    )

    assert await _judge(page, "#del", await _at(page, "#icon")) == (True, "control-above")


async def test_indexless_div_tile_refused(page):
    """Stated limit: a listener-only <div> is no control, so a hit on its inner span is not it."""
    await page.set_content(
        '<div class="tile" id="t1" onclick="void 0" style="width:120px;padding:20px">'
        "<span>Icons</span></div>"
    )
    ok, reason = await _judge(page, "#t1", await _at(page, "#t1 span"))

    assert ok is False
    found = await _named(page, "#t1", "<div id=t1 class=tile>")
    assert reason == f"finds {found}; the element you pointed at is " + await _named(
        page, "#t1 span", "<span>"
    )


async def test_flatpickr_button_to_input(page):
    await page.set_content(
        '<div class="flatpickr"><input class="flatpickr-input" type="text" placeholder="Pick">'
        '<a class="input-button" title="toggle" style="display:inline-block;padding:8px">'
        '<i class="icon-calendar" style="display:inline-block;width:20px;height:20px"></i></a>'
        "</div>"
    )
    point = await _at(page, ".icon-calendar")

    assert await _judge(page, ".flatpickr-input", point) == (True, "only-control")


async def test_same_control_other_item_refused(page):
    await page.set_content(TODOMVC)
    ok, reason = await _judge(page, FIRST_TOGGLE, await _at(page, "li:nth-child(2) label"))

    assert ok is False
    assert reason.endswith(
        "the element you pointed at is " + await _named(page, "li:nth-child(2) label", "<label>")
    )


async def test_two_links_are_told_apart_by_position(page):
    """Two bare <a>: the refusal names each by its tag and its box centre, never its text."""
    await page.set_content(
        '<table><tr><td><a href="#">edit</a></td></tr><tr><td><a href="#">edit</a></td></tr>'
        "</table>"
    )
    first, second = "tr:nth-child(1) a", "tr:nth-child(2) a"
    ok, reason = await _judge(page, first, await _at(page, second))

    assert ok is False
    found, pointed = await _named(page, first, "<a>"), await _named(page, second, "<a>")
    assert found != pointed
    assert reason == f"finds {found}; the element you pointed at is {pointed}"


async def test_two_checkboxes_in_one_item_refused(page):
    await page.set_content(
        '<ul><li><div class="view"><input type="checkbox" class="toggle">'
        '<input type="checkbox" class="star" style="width:30px;height:30px">'
        "<label>Buy milk</label></div></li></ul>"
    )

    assert (await _judge(page, ".toggle", await _at(page, "label")))[0] is False
    assert (await _judge(page, ".toggle", await _at(page, ".star")))[0] is False
    assert await _judge(page, ".star", await _at(page, ".star")) == (True, "same")


async def test_overlay_covering_target_refused(page):
    await page.set_content(
        '<div id="app"><div class="card"><button id="buy">Buy</button></div></div>'
        '<div id="cookie" style="position:fixed;inset:0;background:rgba(0,0,0,.3)">'
        "We use cookies</div>"
    )
    ok, reason = await _judge(page, "#buy", await _centre(page.locator("#buy")))

    assert ok is False
    found = await _named(page, "#buy", "<button id=buy>")
    pointed = await _named(page, "#cookie", "<div id=cookie>")
    assert reason == f"finds {found}; the element you pointed at is {pointed}"


async def test_detached_target_unreadable(page):
    """A React re-render between the hit-test and the check: the locator finds the new node."""
    await page.set_content(TODOMVC)
    target = await pointed_target(page, None, None, False, await _at(page, FIRST_TOGGLE))
    await page.evaluate(
        "() => { const li = document.querySelector('li'); li.replaceWith(li.cloneNode(true)); }"
    )

    assert await proven(page, None, FIRST_TOGGLE, target, False) == (False, "unreadable")


async def test_frame_element_proven_in_frame(page):
    await page.set_content(
        '<div style="height:300px"></div>'
        '<iframe id="f" style="margin-left:400px;width:400px;height:200px" '
        "srcdoc=\"<button id='inner' style='margin:60px'>Go</button>\"></iframe>"
    )
    point = await _at(page, "#inner", FRAME)

    assert await _judge(page, f"{FRAME} >>> id=inner", point, frame=FRAME) == (True, "same")


async def test_open_shadow_element_proven(page):
    await page.set_content(
        '<div id="host" style="margin:100px"></div><script>'
        "document.getElementById('host').attachShadow({mode: 'open'}).innerHTML ="
        ' \'<button id="inner" style="padding:20px">Go</button>\';</script>'
    )

    assert await _judge(page, "#inner", await _at(page, "#inner")) == (True, "same")


async def test_collection_member_proven(page):
    await page.set_content(
        '<ul id="list" style="padding:30px"><li><a href="#">One</a></li>'
        '<li><a href="#">Two</a></li><li><a href="#">Three</a></li></ul><p id="out">Other</p>'
    )
    box = await page.locator("#list").bounding_box()
    on_list = (box["x"] + 5, box["y"] + 5)  # the list's own padding: the list holds the matches

    assert await _judge(page, "#list a", await _at(page, "text=Two"), collection=True) == (
        True,
        "collection",
    )
    assert await _judge(page, "#list a", on_list, collection=True) == (True, "collection")
    ok, _ = await _judge(page, "#list a", await _at(page, "#out"), collection=True)
    assert ok is False


async def test_select_option_refused(page):
    await page.set_content(
        '<select id="dropdown"><option value="1">Option 1</option>'
        '<option value="2">Option 2</option></select>'
    )
    data = await _data(page.locator("#dropdown"))
    ok, _ = await _judge(page, '#dropdown option[value="2"]', data=data)

    assert ok is False


async def test_hidden_input_proxy_kept(page):
    await page.set_content(
        '<div class="sw"><input type="checkbox" id="real" '
        'style="opacity:0;position:absolute;width:0;height:0">'
        '<span class="slider" style="display:inline-block;width:60px;height:30px"></span></div>'
    )
    proxy = (await resolve_hidden_input_proxy(page, "id=real"))["locator"]

    assert await _judge(page, proxy, await _at(page, ".slider")) == (True, "same")


async def test_visible_filter_locator_proven(page):
    await page.set_content(
        '<button class="save" style="display:none">Save</button><button class="save">Save</button>'
    )
    point = await _at(page, "button.save >> visible=true")

    assert await _judge(page, "button.save >> visible=true", point) == (True, "same")


async def test_contenteditable_editor_in_frame_proven(page):
    """bench q09: the editor body ships; the hit is its inner <p>."""
    frame = 'iframe[id="mce_0_ifr"]'
    await page.set_content(
        '<iframe id="mce_0_ifr" style="width:500px;height:200px" srcdoc="'
        "<body id='tinymce' contenteditable='true'><p style='margin:40px'>Your content</p></body>"
        '"></iframe>'
    )
    point = await _at(page, "p", frame)

    assert await _judge(page, f"{frame} >>> id=tinymce", point, frame=frame) == (
        True,
        "control-above",
    )


EDITOR_FRAME = 'iframe[id="mce_0_ifr"]'


async def _editor_call(page, caplog, x, y, data, *, by_index, expected_text=None):
    """The q09 input step with the agent's candidate ``id=tinymce``, as registration calls it."""
    with caplog.at_level(logging.INFO, logger="browser_service.agent.actions"):
        return await find_unique_locator_action(
            x=x,
            y=y,
            element_id="elem_1",
            element_description="the body of the text editor inside the iframe",
            expected_text=expected_text,
            candidate_locator="id=tinymce",
            element_data=data,
            page=page,
            iframe_context=EDITOR_FRAME,
            is_collection=False,
            action="input",
            pointed_by_index=by_index,
        )


def _assert_editor_body_proven(out, caplog):
    assert out["found"] is True
    assert strip_frame(out["best_locator"], EDITOR_FRAME) == "id=tinymce"
    assert any(m.endswith("(signal: candidate-proven)") for m in caplog.messages)
    assert any(m.endswith("(signal: pointed-identity-proven)") for m in caplog.messages)


@pytest.mark.parametrize("height", [200, 300])
async def test_editor_frame_centre_after_the_frame_swap_proven(page, caplog, height):
    """July TinyMCE q09: the agent indexed the <iframe>, the frame lookup swapped in another box
    (not by index), so the call is judged at the frame's centre — below a one-line editor body, on
    the frame's <html>. A contenteditable body is a control; that point names it."""
    await page.set_content(
        f'<iframe id="mce_0_ifr" style="width:600px;height:{height}px" srcdoc="'
        "<body id='tinymce' contenteditable='true' style='margin:16px'>"
        "<p>Your content goes here.</p></body>"
        '"></iframe>'
    )
    await page.frame_locator(EDITOR_FRAME).locator("p").wait_for()
    box = await page.locator(EDITOR_FRAME).bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    swapped = {"tagName": "div", "textContent": "notice", "xpath": "html/body/div"}

    out = await _editor_call(
        page, caplog, x, y, swapped, by_index=False, expected_text="Your content goes here."
    )

    _assert_editor_body_proven(out, caplog)


async def test_indexed_editor_body_proven(page, caplog):
    """The agent indexed the editor's own contenteditable <body>."""
    await page.set_content(
        '<iframe id="mce_0_ifr" style="width:500px;height:200px" srcdoc="'
        "<body id='tinymce' class='mce-content-body' contenteditable='true'>"
        "<p style='margin:40px'>Your content goes here.</p></body>"
        '"></iframe>'
    )
    x, y = await _at(page, "p", EDITOR_FRAME)
    data = {
        "tagName": "body",
        "id": "tinymce",
        "className": "mce-content-body",
        "textContent": "Your content goes here.",
        "xpath": "html/body",
    }

    out = await _editor_call(page, caplog, x, y, data, by_index=True)

    _assert_editor_body_proven(out, caplog)


async def test_label_result_for_input_hit_proven(page):
    await page.set_content(
        '<div><label for="x">Name</label></div><div><div><input id="x"></div></div>'
    )

    assert await _judge(page, 'label[for="x"]', await _at(page, "#x")) == (True, "only-control")


# ---------------------------------------------------------------------------
# A proof for a control must be the control (d19)
# ---------------------------------------------------------------------------

SWITCH = (
    '<div><input id="a" type="checkbox" style="opacity:0;position:absolute;width:0;height:0">'
    '<label class="sl" style="display:inline-block;width:40px;height:20px" '
    'onclick="a.checked=!a.checked"></label></div>'
)


# Two searchable dropdowns: the focusable field and the widget around it (or inside it) act as one.
SELECT2 = "".join(
    '<div><span class="s2" role="combobox" tabindex="0" style="display:inline-block;width:200px">'
    f'<span class="r" role="textbox">{n}</span></span></div>'
    for n in ("India", "Red")
)
VUE_SELECT = "".join(
    f'<div class="vs" role="combobox" aria-label="Search for {n}">'
    f'<span class="sel">x</span><input type="search" class="q">'
    '<button class="clear" title="Clear">x</button></div>'
    for n in ("option", "color")
)


@pytest.mark.parametrize(
    ("html", "target", "locator", "relation"),
    [
        pytest.param(SELECT2, ".s2 >> nth=0", 'text="India"', "only-control", id="select2"),
        pytest.param(
            VUE_SELECT,
            ".q >> nth=0",
            '[aria-label="Search for option"]',
            "only-control",
            id="vue-select",
        ),
        pytest.param(
            VUE_SELECT,
            ".clear >> nth=0",
            '[aria-label="Search for option"]',
            "",
            id="vue-select-clear-button",
        ),
        pytest.param(
            '<div><input class="t" type="checkbox"><label>Buy</label></div>',
            ".t",
            "label",
            "",
            id="label-of-nothing",
        ),
        pytest.param(
            '<li><input class="t" type="checkbox"><button>Buy</button></li>',
            ".t",
            "button",
            "",
            id="button-beside-checkbox",
        ),
        pytest.param(
            '<li><input class="t" type="checkbox"><a href="#">Buy</a></li>',
            ".t",
            "a",
            "",
            id="link-beside-checkbox",
        ),
        pytest.param(
            '<div><a href="#" class="t">Tab</a><button>x</button></div>',
            ".t",
            "button",
            "",
            id="close-beside-tab",
        ),
        pytest.param(
            '<div><label for="o">News <i class="t" role="checkbox">[]</i></label><input id="o"></div>',
            ".t",
            "label",
            "",
            id="label-around-owns-another-control",
        ),
        pytest.param(SWITCH, "#a", "label", "only-control", id="drawn-switch"),
        pytest.param(
            '<div><div class="t" role="checkbox"><i>[]</i><label>News</label></div></div>',
            ".t",
            "label",
            "only-control",
            id="label-inside-role-checkbox",
        ),
        pytest.param(
            '<div><label><span class="t" role="checkbox"><input type="checkbox"><b>[]</b></span>'
            "<span>News</span></label></div>",
            ".t",
            "label",
            "only-control",
            id="label-around-role-checkbox",
        ),
        pytest.param(
            '<div><label>News <span class="t" role="checkbox">[]</span></label></div>',
            ".t",
            "label",
            "only-control",
            id="label-around-owns-nothing",
        ),
        pytest.param(
            '<div><button class="t">Browse</button><input class="f" type="file"></div>',
            ".t",
            ".f",
            "only-control",
            id="form-field-beside-button",
        ),
        pytest.param(
            '<div><i class="t">v</i><button>Go</button></div>',
            ".t",
            "button",
            "only-control",
            id="target-is-no-control",
        ),
    ],
)
async def test_a_proof_for_a_control_is_the_control(page, html, target, locator, relation):
    await page.set_content(html)
    pointed = await page.locator(target).element_handle()
    ok, why = await proven(page, None, locator, pointed, False)

    assert (ok, why if ok else "") == (bool(relation), relation)


# ---------------------------------------------------------------------------
# One second search for the pointed control after a refusal (d24, d25)
# ---------------------------------------------------------------------------


def _table(*rows):
    cells = ("".join(f"<td>{c}</td>" for c in row) for row in rows)
    return "<table>" + "".join(f"<tr>{row}</tr>" for row in cells) + "</table>"


BOX = '<input type="checkbox">'
EDIT = '<button class="e">Edit</button>'
SVG = "<svg width=16 height=16></svg>"
PIG = "<div>" + "".join(f'<button class="c"><b>{n}</b></button>' for n in ("Cat", "Pig")) + "</div>"
PIGEON = PIG.replace("Cat", "Pigeon")
ROUTER = (
    '<div><input type="radio" id="male" name="g" class="form-check-input">'
    '<label for="male">Male</label></div><div style="height:900px"></div>'
    + _table(
        *((i, n, "$1", BOX) for i, n in enumerate(("Smart Home Hub", "Router", "Portable Charger")))
    ).replace("<table>", '<table id="productTable" style="margin-left:300px">')
)
TODO = (
    "<ul>"
    + "".join(
        f'<li data-testid="todo-item"><div><input type="checkbox" data-testid="toggle">'
        f"<label>{t}</label><button></button></div></li>"
        for t in ("Buy milk", "Walk the dog")
    )
    + "</ul>"
)
NAV = '<nav><a href="#a"><span>Home</span></a><a href="#b"><span>About</span></a></nav>'
TABS = '<ul role="tablist">%s</ul>' % "".join(
    f'<li role="tab" tabindex="0" style="float:left"><a href="#t{i}" role="presentation" '
    f'tabindex="-1" id="ui-id-{i}">{n}</a></li>'
    for i, n in enumerate(("Order", "Order history"))
)
SWITCH_BUTTON = '<button role="switch" aria-checked="false" style="width:40px;height:20px"><span></span></button>'
DIV_GRID = '<div role="grid">%s</div>' % "".join(
    f'<div role="row"><span role="gridcell">{n}</span><span role="gridcell">{BOX}</span></div>'
    for n in ("Hub", "Router")
)
ICONS = [
    (n, f'<button class="ed">{SVG}</button><a href="#x" class="del">{SVG}</a>')
    for n in ("Hub", "Router")
]


def _beside_box(control):
    return "<ul>" + "".join(f"<li>{BOX}{control.format(n)}</li>" for n in ("Buy", "Walk")) + "</ul>"


async def _find(
    page,
    selector,
    text,
    *,
    hint,
    desc="the element",
    by_index=True,
    anchor=None,
    frame=None,
    **call,
):
    """The real action on ``selector``, pointed at by index or by its centre."""
    root = page.frame_locator(frame) if frame else page
    element = root.locator(selector)
    await element.scroll_into_view_if_needed()
    x, y = await _centre(element)
    return await find_unique_locator_action(
        x=x,
        y=y,
        element_id="elem_1",
        element_description=desc,
        expected_text=text,
        element_data=await element.evaluate(ELEMENT_DATA_JS) if by_index else None,
        page=page,
        iframe_context=frame,
        is_collection=False,
        vision_type_hint=hint,
        row_anchor_text=anchor,
        **{"action": "click", "vision_point": (x, y), "pointed_by_index": by_index, **call},
    )


def _second_search_lines(caplog):
    return [m for m in caplog.messages if m.endswith("(signal: pointed-second-search)")]


ROUTER_BOX = 'tr:has-text("Router") >> input[type="checkbox"]'


@pytest.mark.parametrize(
    ("html", "selector", "text", "anchor", "hint", "by_index", "locator"),
    [
        (PIG, "button >> nth=1", "Pig", None, "button", True, 'role=button[name="Pig"]'),
        (PIGEON, "button >> nth=1", "Pig", None, "button", True, 'role=button[name="Pig"]'),
        (NAV, "a >> nth=1", "About", None, "link", True, 'role=link[name="About"]'),
        (TABS, "li >> nth=0", "Order", None, "tab", True, 'role=tab[name="Order"]'),
        (
            _table(*((n, SWITCH_BUTTON) for n in ("Hub", "Router"))),
            "tr:nth-child(2) button",
            "Router",
            "Router",
            "switch",
            True,
            'tr:has-text("Router") >> button[role="switch"]',
        ),
        (ROUTER, "tr:nth-child(2) input", "Router", None, "checkbox", True, ROUTER_BOX),
        (
            TODO,
            "li:first-child input",
            "Buy milk",
            "Buy milk",
            "checkbox",
            False,
            'li:has-text("Buy milk") >> [data-testid="toggle"]',
        ),
        (
            _table(("Hub", "none"), ("Router", "<button><b>Edit</b></button>")),
            "tr:nth-child(2) button",
            "Edit",
            "Router",
            "button",
            True,
            'role=button[name="Edit"]',
        ),
        (
            _beside_box('<button class="t">{}</button>'),
            "li:first-child input",
            "Buy",
            None,
            "checkbox",
            True,
            'li:has-text("Buy") >> input[type="checkbox"]',
        ),
        (
            _beside_box('<a href="#t">{}</a>'),
            "li:first-child input",
            "Buy",
            None,
            "checkbox",
            True,
            'li:has-text("Buy") >> input[type="checkbox"]',
        ),
    ],
    ids=[
        "pig",
        "pigeon",
        "link",
        "tab",
        "switch-in-row",
        "router-no-anchor",
        "todo",
        "own-text-in-the-steps-row",
        "button-beside-box",
        "link-beside-box",
    ],
)
async def test_second_search_ships_the_pointed_control(
    page, caplog, html, selector, text, anchor, hint, by_index, locator
):
    await page.set_content(html)
    with caplog.at_level(logging.INFO, logger="browser_service.agent.actions"):
        out = await _find(
            page,
            selector,
            text,
            hint=hint,
            desc=f"{hint} INPUT element for the {text} row"
            if hint == "checkbox"
            else f"{text} {hint}",
            anchor=anchor,
            by_index=by_index,
        )

    assert (out["found"], out["best_locator"]) == (True, locator)
    assert "identity_unproven" not in out
    pointed = await page.locator(selector).element_handle()
    assert await proven(page, None, locator, pointed, False) == (True, "same")
    # Words the element shows itself need no second search since 26 Dec 2026; the words of its row do.
    lines = _second_search_lines(caplog)
    first = out["approach_metrics"]["locator_approach"] == "pointed_element"
    assert first or ["shipped" in line for line in lines] == [True]


async def test_a_row_anchor_needs_no_second_search(page, caplog):
    """The radio "Male" left of the table was taken for the box of "Router" until 26 Dec 2026, and only the
    second search found the right one."""
    await page.set_content(ROUTER)
    selector = "tr:nth-child(2) input"
    with caplog.at_level(logging.INFO, logger="browser_service.agent.actions"):
        out = await _find(page, selector, "Router", hint="checkbox", anchor="Router")
    assert (out["found"], out["best_locator"]) == (True, ROUTER_BOX)
    pointed = await page.locator(selector).element_handle()
    assert await proven(page, None, ROUTER_BOX, pointed, False) == (True, "same")
    assert _second_search_lines(caplog) == []


@pytest.mark.parametrize(
    ("html", "selector", "text", "hint"),
    [
        (PIG, "button >> nth=1", "Pig", "button"),
        (NAV, "a >> nth=1", "About", "link"),
        (TODO, "li:first-child input", "Buy milk", "checkbox"),
        (
            '<div><input type="checkbox" id="tos"><label for="tos">I agree</label></div>',
            "#tos",
            "I agree",
            "checkbox",
        ),
        (
            '<div><label><input type="checkbox" name="r"> Remember me</label></div>',
            "input",
            "Remember me",
            "checkbox",
        ),
    ],
    ids=["pig-point", "link-point", "todo-index", "label-for", "label-around"],
)
async def test_a_proven_first_answer_starts_no_second_search(
    page, caplog, html, selector, text, hint
):
    """The other way of pointing at the same pages, and the labels that own their control."""
    await page.set_content(html)
    with caplog.at_level(logging.INFO, logger="browser_service.agent.actions"):
        out = await _find(page, selector, text, hint=hint, by_index=html == TODO)

    assert out["found"] is True
    assert _second_search_lines(caplog) == []


async def test_script_switch_still_ships(page):
    await page.set_content(SWITCH)
    out = await _find(page, "#a", "Wifi", hint="checkbox")

    assert (out["found"], out["best_locator"]) == (True, 'input[id="a"] + label')


@pytest.mark.parametrize("by_index", [True, False], ids=["index", "point"])
@pytest.mark.parametrize(
    ("html", "selector", "text", "anchor", "hint"),
    [
        pytest.param(
            _table(("Hub", EDIT), ("Router", EDIT), ("Charger", EDIT)),
            "tr:nth-child(3) button",
            "Edit",
            "Router",
            "button",
            id="editrow",
        ),
        pytest.param(
            _table(*ICONS), "tr:nth-child(2) a", "Router", "Router", "button", id="iconbtns"
        ),
        pytest.param(
            _table(("Hub", "Router", BOX), ("Router", "Modem", BOX)),
            "tr:nth-child(1) input",
            "Router",
            "Router",
            "checkbox",
            id="othercol",
        ),
        pytest.param(
            _table(("Hub", "Red", BOX), ("Hub", "Blue", BOX)),
            "tr:nth-child(1) input",
            "Hub",
            "Hub",
            "checkbox",
            id="samename",
        ),
        pytest.param(
            f'<ul><li><a href="#m"><span>Shop</span></a><button class="caret">{SVG}</button>'
            '<ul><li><a href="#1"><span>Mugs</span></a></li></ul></li></ul>',
            ".caret",
            "Shop",
            None,
            "link",
            id="menuli",
        ),
        pytest.param(
            _table(
                *(
                    (n, f'<button class="ed">{SVG}</button><a href="#x" title="Delete">{SVG}</a>')
                    for n in ("Hub", "Router")
                )
            ),
            "tr:nth-child(2) a",
            "Router",
            "Router",
            "button",
            id="iconcls",
        ),
        pytest.param(PIG, "button >> nth=0", "Pig", None, "button", id="wrongbtn"),
        pytest.param(
            ROUTER, "tr:nth-child(3) input", "Router", "Router", "checkbox", id="wrongrow"
        ),
        pytest.param(
            '<ul><li><a href="#"><span>Inbox</span></a><button id="x"><i>x</i></button></li></ul>',
            "#x",
            "Inbox",
            None,
            "link",
            id="closex",
        ),
        pytest.param(
            _table(
                *(
                    (n, '<input type="checkbox" class="a"><input type="checkbox" class="b">')
                    for n in ("Home", "Work")
                )
            ),
            "tr:first-child .b",
            "Home",
            "Home",
            "checkbox",
            id="twobox",
        ),
        pytest.param(
            _table(*((n, BOX, '<a href="#d" title="Delete">x</a>') for n in ("Hub", "Router"))),
            "tr:nth-child(2) input",
            "Router",
            None,
            "link",
            id="kind-noanchor",
        ),
        pytest.param(
            _table(("Router", BOX), ("Router Pro", BOX)),
            "tr:nth-child(1) input",
            "Router",
            "Router",
            "checkbox",
            id="prefix",
        ),
        pytest.param(
            _table(("Hub", "Active", BOX), ("Router", "Idle", BOX)),
            "tr:nth-child(1) input",
            "Active",
            "Router",
            "checkbox",
            id="row-text-of-another-row",
        ),
    ],
)
async def test_second_search_ships_nothing_on_a_wrong_point(
    page, html, selector, text, anchor, hint, by_index
):
    """The agent pointed at the wrong control, or the right one has no lasting name: refused."""
    await page.set_content(html)
    out = await _find(page, selector, text, hint=hint, anchor=anchor, by_index=by_index)

    assert (out["found"], out["best_locator"]) == (False, None)
    assert out["error"]  # the gate's refusal, or since 26 Dec 2026 none was found for it to refuse


async def test_own_text_in_another_row_starts_no_second_search(page, caplog):
    await page.set_content(_table(("Hub", "<button><b>Edit</b></button>"), ("Router", "none")))
    with caplog.at_level(logging.INFO, logger="browser_service.agent.actions"):
        out = await _find(page, "button", "Edit", hint="button", anchor="Router")

    assert (out["found"], out["best_locator"]) == (False, None)
    assert _second_search_lines(caplog) == []


@pytest.mark.parametrize("by_index", [True, False], ids=["index", "point"])
async def test_a_wrong_arrow_ships_nothing(page, by_index):
    await page.set_content("<div><button>‹</button><span>July 2026</span><button>›</button></div>")
    out = await _find(
        page, "button >> nth=0", "›", hint="button", desc="next month arrow", by_index=by_index
    )

    assert out["found"] is False


@pytest.mark.parametrize("action", ["check", "uncheck"])
async def test_a_check_step_needs_no_type_hint(page, action):
    await page.set_content(ROUTER)
    out = await _find(page, "tr:nth-child(2) input", "Router", hint=None, action=action)

    assert out["best_locator"] == ROUTER_BOX


@pytest.mark.parametrize(
    ("html", "selector", "text", "hint", "locator"),
    [
        (
            "<style>b { pointer-events: none; }</style>" + PIG,
            "button >> nth=1",
            "Pig",
            "button",
            'role=button[name="Pig"]',
        ),
        (
            TODO,
            "li:first-child input",
            "Buy milk",
            "checkbox",
            'li:has-text("Buy milk") >> [data-testid="toggle"]',
        ),
    ],
    ids=["own-text", "row-text"],
)
async def test_second_search_in_a_frame_keeps_the_hop(page, html, selector, text, hint, locator):
    await page.set_content('<iframe id="f" style="width:900px;height:700px"></iframe>')
    await page.locator("#f").evaluate("(f, html) => { f.srcdoc = html; }", html)
    await page.frame_locator(FRAME).locator(selector).wait_for()
    out = await _find(page, selector, text, hint=hint, by_index=False, frame=FRAME)

    assert (out["found"], out["best_locator"]) == (True, f"{FRAME} >>> {locator}")


@pytest.mark.parametrize(
    ("html", "selector", "text", "anchor", "belongs"),
    [
        ('<input id="t" type="submit" value="Send">', "#t", " SEND ", None, True),
        ('<input id="t" type="text" value="typed">', "#t", "typed", None, False),
        ('<div id="t" contenteditable nlrf-secret>s3cret</div>', "#t", "s3cret", None, False),
        (f"<ul><li>{BOX}<div nlrf-secret>s3cret</div></li></ul>", "input", "s3cret", None, False),
        (f"<ul><li>{BOX}<div>Buy\n  milk</div></li></ul>", "input", "buy milk", None, True),
        ("<p id='t'>Pig</p>", "#t", "Pig", None, False),
        (PIG, "button >> nth=1", "Pi", None, False),
        ("<button id='t' style='text-transform:uppercase'>Pig</button>", "#t", "PIG", None, True),
        (PIG, "button >> nth=1", "Pig", " PIG ", True),
        (PIG, "button >> nth=1", "Pig", "Cat", False),
        (ROUTER, "tr:nth-child(2) input", "Router", "$1", True),
        (ROUTER, "tr:nth-child(2) input", "Router", "Hub", False),
        (DIV_GRID, "[role=row]:nth-child(2) input", "Router", "Router", True),
    ],
    ids=[
        "caption",
        "typed",
        "secret",
        "secret-in-row",
        "folded",
        "no-control",
        "part",
        "upper",
        "no-row-own-anchor",
        "no-row-other-anchor",
        "anchor-in-row",
        "anchor-of-another-row",
        "div-grid",
    ],
)
async def test_text_belongs(page, html, selector, text, anchor, belongs):
    await page.set_content(html)
    target = await page.locator(selector).element_handle()

    assert bool(await text_belongs(target, text, anchor, True)) is belongs

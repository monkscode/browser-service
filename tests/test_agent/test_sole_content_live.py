"""An element and its sole content are one target for a click (plan 2026-12-23, A3), on real Chromium.

A menu entry, a tile or a table cell without a role holds one <div> / <b> / <span> with all its text.
The agent points at the one and the text search finds the other: today's gate knows no relation between
them and refuses (sweep d23, d25). ``sole_content`` accepts the pair when a click on the pick acts on
the pointed element and nothing else is drawn that the agent could have meant instead.

    pytest tests/test_agent/test_sole_content_live.py -m fixture
"""

import logging

import pytest

from browser_service.locators.pointed_identity import pointed_target, sole_content
from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

STYLE = """<style>
 li,.tile,td{width:220px;height:40px;padding:8px;position:relative;list-style:none}
 .x{position:absolute;right:4px;top:4px;width:16px;height:16px}
 .ico::before,.after::after{content:'\\00d7';position:absolute;right:4px;top:4px}
 .clear::after{content:'';display:table;clear:both}
 .sprite{background:url("data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg'/>") no-repeat right}
</style>"""


async def _centre(page, selector, dx=0, dy=0):
    box = await page.locator(selector).first.bounding_box()
    return box["x"] + box["width"] / 2 + dx, box["y"] + box["height"] / 2 + dy


async def _pair(page, pick, pointed, agent=None, frame=None):
    root = page.frame_locator(frame) if frame else page
    target = await root.locator(pointed).element_handle()
    return await sole_content(page, frame, f"{frame} >>> {pick}" if frame else pick, target, agent)


@pytest.mark.parametrize(
    "html, outer, inner",
    [
        ("<ul><li id=o><div id=i>Dog</div></li><li><div>Cat</div></li></ul>", "#o", "#i"),
        ("<div class=tile id=o><b id=i>Dog</b></div>", "#o", "#i"),
        ("<table><tr><td id=o><span id=i>Dog</span></td><td>4</td></tr></table>", "#o", "#i"),
        ("<ul><li id=o><div><p><b id=i>Dog\n food</b></p></div></li></ul>", "#o", "#i"),
        ("<ul><li id=o class=clear><div id=i class=clear>Dog</div></li></ul>", "#o", "#i"),
        # what nobody sees is nothing the agent could have meant
        ("<ul><li id=o><div id=i>Dog</div><img class=x style='opacity:0'></li></ul>", "#o", "#i"),
    ],
    ids=["entry", "tile", "cell", "three-deep", "clearfix", "unseen-picture"],
)
async def test_one_holds_the_other_up_and_down(html, outer, inner):
    fitted = "<style>#o{height:auto} #i{display:block}</style>"  # the text lies on the middle
    async with open_page(STYLE + fitted + html) as page:
        assert await _pair(page, inner, outer) is True
        assert await _pair(page, outer, inner) is True


@pytest.mark.parametrize(
    "html",
    [
        "<li id=o><div id=i>Dog</div><button class=x aria-label=Remove></button></li>",
        "<li id=o><div id=i>Dog</div><a class=x href='#'><i></i></a></li>",
        "<li id=o><div id=i>Dog</div><input type=checkbox class=x></li>",
        "<li id=o><div id=i>Dog</div><div role=button tabindex=0 class=x></div></li>",
        "<li id=o><div id=i>Dog</div><b>3</b></li>",
        "<li id=o><a href='#d'><div id=i>Dog</div></a></li>",
        "<li id=o><div id=i></div></li>",
        "<li id=o><div id=i contenteditable>Dog</div></li>",
        "<li id=o><textarea id=i>Dog</textarea></li>",
        "<li id=o contenteditable><div id=i>Dog</div></li>",
    ],
    ids=[
        "remove-button",
        "icon-link",
        "checkbox",
        "aria-button",
        "a-count-beside",
        "a-link-between",
        "no-text",
        "editor",
        "textarea",
        "inside-an-editor",
    ],
)
async def test_another_control_another_text_or_a_field_is_refused(html):
    async with open_page(f"{STYLE}<ul>{html}</ul>") as page:
        assert await _pair(page, "#i", "#o") is False
        assert await _pair(page, "#o", "#i") is False


async def test_neighbours_and_the_whole_list_are_refused():
    html = "<ul id=all><li id=a><div id=ai>Dog</div></li><li id=b><div id=bi>Dog</div></li></ul>"
    async with open_page(STYLE + html) as page:
        for pick, pointed in (("#a", "#b"), ("#ai", "#b"), ("#a", "#bi"), ("#all", "#ai")):
            assert await _pair(page, pick, pointed) is False, (pick, pointed)
        assert await _pair(page, "li", "#ai") is False  # two matches


@pytest.mark.parametrize(
    "html",
    [
        "<li id=o class=after><div id=i style='width:60px'>Dog</div></li>",
        "<li id=o class=sprite><div id=i style='width:60px'>Dog</div></li>",
        "<li id=o><div id=i style='width:60px'>Dog</div><i class='x sprite'></i></li>",
        "<li id=o><div id=i style='width:60px'>Dog</div><i class='x ico'></i></li>",
        "<li id=o><div id=i style='width:60px'>Dog</div><i class=x style='background:red'></i></li>",
        "<li id=o><div id=i style='width:60px'>Dog</div><i class=x style='border:1px solid'></i></li>",
        "<li id=o><div id=i style='width:60px'>Dog</div><svg class=x></svg></li>",
        "<li id=o><div id=i style='width:60px'>Dog</div><img class=x alt=''></li>",
        # an outer shadow hides no text (read_target.py), but here it is a mark somebody can see
        "<style>#o::after{content:'';position:absolute;right:4px;top:4px;width:9px;height:9px;"
        "box-shadow:0 1px 1px red}</style><li id=o><div id=i style='width:60px'>Dog</div></li>",
        "<li id=o><div id=i style='width:60px'>Dog</div>"
        "<i class=x style='box-shadow:0 1px 1px red'></i></li>",
    ],
    ids=[
        "after",
        "background",
        "sprite-in",
        "icon-font",
        "colour",
        "border",
        "svg",
        "img",
        "after-shadow",
        "shadow",
    ],
)
async def test_a_drawn_icon_beside_the_text_counts_unless_the_agent_pointed_at_the_text(html):
    """A close icon drawn by CSS: the agent that pointed at the entry may have meant the icon."""
    async with open_page(f"{STYLE}<ul>{html}</ul>") as page:
        icon, text = await _centre(page, "#o", dx=100), await _centre(page, "#i")
        assert await _pair(page, "#i", "#o") is False
        assert await _pair(page, "#i", "#o", icon) is False
        assert await _pair(page, "#i", "#o", text) is True


@pytest.mark.parametrize(
    "extra",
    [
        "<div style='position:fixed;inset:0;background:#fff'>A dialog</div>",
        "<div style='position:fixed;inset:0'></div>",
        "<style>#o{position:absolute;top:3000px}</style>",
        "<style>#o{pointer-events:none}</style>",
        "<style>#o{visibility:hidden}</style>",
        "<style>#o{display:none}</style>",
    ],
    ids=["covered", "click-shield", "off-screen", "no-pointer", "hidden", "not-rendered"],
)
async def test_a_click_that_would_not_reach_the_pointed_one_is_refused(extra):
    async with open_page(f"{STYLE}<ul><li id=o><div id=i>Dog</div></li></ul>{extra}") as page:
        assert await _pair(page, "#i", "#o") is False
        assert await _pair(page, "#o", "#i") is False


async def test_the_centre_of_a_wide_pick_that_misses_the_pointed_text_is_refused():
    """The click goes to the centre of the pick: here beside the pointed word."""
    html = "<div id=o style='width:900px;height:200px'><b id=i>Dog</b></div>"
    async with open_page(html) as page:
        assert await _pair(page, "#o", "#i") is False
        assert await _pair(page, "#i", "#o") is True


async def test_an_open_shadow_root_is_refused():
    html = (
        "<ul><li id=o><div id=i>Dog</div><x-close class=x></x-close></li></ul><x-menu></x-menu>"
        "<script>const root = (s, h) => { document.querySelector(s).attachShadow({mode: 'open'})"
        ".innerHTML = h; };"
        "root('x-close', '<button>x</button>'); root('x-menu', '<p id=so><b id=si>Cat</b></p>');</script>"
    )
    async with open_page(STYLE + html) as page:
        assert await _pair(page, "#i", "#o") is False
        assert await _pair(page, "#si", "#so") is False


async def test_the_pair_stands_in_the_row_the_step_names():
    rows = "".join(
        f"<tr><td>{n}</td><td class=o><b class=i>Edit</b></td></tr>" for n in ("Hub", "Router")
    )
    async with open_page(f"{STYLE}<table>{rows}</table>") as page:
        cell = await page.locator(".o >> nth=0").element_handle()
        for anchor, stands in ((None, True), ("hub", True), ("Router", False)):
            pick = ".i >> nth=0"
            assert await sole_content(page, None, pick, cell, None, anchor) is stands, anchor


async def test_inside_a_frame():
    html = f"{STYLE}<ul><li id=o class=after><div id=i style='width:60px'>Dog</div></li></ul>"
    page_html = "<h1>App</h1><iframe id=f width=500 height=300></iframe>"
    async with open_page(page_html) as page:
        await page.locator("#f").evaluate("(f, html) => { f.srcdoc = html; }", html)
        frame = 'iframe[id="f"]'
        await page.frame_locator(frame).locator("#i").wait_for()
        box = await page.frame_locator(frame).locator("#i").bounding_box()
        on_text = (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        assert await _pair(page, "#i", "#o", on_text, frame) is True
        assert await _pair(page, "#i", "#o", (on_text[0] + 150, on_text[1]), frame) is False


async def test_an_element_replaced_between_the_point_and_the_check_is_refused():
    async with open_page(f"{STYLE}<ul><li id=o><div id=i>Dog</div></li></ul>") as page:
        target = await pointed_target(page, None, None, False, await _centre(page, "#o", dx=105))
        await page.locator("ul").evaluate("u => { u.innerHTML = u.innerHTML; }")
        assert await sole_content(page, None, "#i", target, None) is False


# --- the whole call: the gate accepts it for a click, after its own second search ---

PETS = f"""{STYLE}<h1>Pets</h1><ul>
<li onclick="this.dataset.hit=1"><div class=n>Dog</div></li>
<li onclick="this.dataset.hit=1"><div class=n>Pig</div></li></ul>"""


@pytest.mark.parametrize("by_index", [True, False], ids=["index", "point"])
async def test_the_pointed_menu_entry_is_clicked_by_its_text(by_index, caplog):
    """d23: the entry was indexed, the text search found its <div>; refused twice, NOT FOUND. Since 26 Dec
    2026 the address is made from the entry itself."""
    element = {"id": "elem_1", "action": "click", "description": "Pig in the list", "group": False}
    async with open_page(PETS) as page:
        service = Service(page, [element], index={5: "li >> nth=1"})
        at = await _centre(page, "li >> nth=1", dx=105)  # the entry's padding, beside the <div>
        with caplog.at_level(logging.INFO):
            result = await service.call(
                at, expected_text="Pig", **({"element_index": 5} if by_index else {})
            )
        assert found(result), result
        assert "Pig" in await page.locator(shipped(result)).inner_text()
        assert await page.locator("li >> nth=1").get_attribute("data-hit") == "1"


@pytest.mark.parametrize("action, value", [("input", "x"), ("check", "")])
async def test_only_a_click_takes_the_pair(action, value, caplog):
    element = {"id": "elem_1", "action": action, "value": value, "description": "Pig in the list"}
    async with open_page(PETS) as page:
        service = Service(page, [element], index={5: "li >> nth=1"})
        with caplog.at_level(logging.INFO):
            result = await service.call("li >> nth=1", expected_text="Pig", element_index=5)
        # the entry itself may ship, as every pointed element that cannot do the step: marked so
        assert not found(result) or result.metadata["action_fit"] == "misfit"
    assert "sole-content-proven" not in caplog.text

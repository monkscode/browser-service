"""bs #72 exception on real Chromium: a wordless read of ONE EMPTY display element.

Weekly d21 (the random calculator): the read of the calculator screen, an empty ``div.screen``
not in browser-use's selector map, arrives with no element data and no expected text and was
refused. ``empty_named_target`` lets such a call through only when its candidate names exactly
one empty, visibly rendered element that holds no control or media; the candidate block alone
may then ship it, flagged ``empty_named_read`` for the element verifier.

    pytest tests/test_agent/test_empty_named_read_fixtures.py -m fixture
"""

from pathlib import Path

import pytest
from playwright.async_api import async_playwright

from browser_service.agent.actions import find_unique_locator_action
from browser_service.agent.element_verifier import ELEMENT_FACTS_JS, read_element_facts
from browser_service.locators.pointed_identity import empty_named_target

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

HTML = (
    Path(__file__).resolve().parents[1]
    / "test_locators"
    / "locator_fixtures"
    / "empty_display_calculator.html"
).read_text(encoding="utf-8")

# Only the screen is an empty named target; each other row is one condition that fails.
EXPECTED = {
    ".screen": True,
    ".keys": False,  # its spans show 7 and 8
    ".field": False,  # an <input> used as a display stays refused
    ".pic": False,
    ".gone": False,  # display:none
    ".zero": False,
    ".dup": False,  # counts 2
    ".wrap": False,  # holds an <svg>
    ".said": False,  # shows 5
    ".sr": False,  # the bs #72 announcer shape: 1x1, clipped
    ".tiny": False,  # 4x4
    ".clear": False,  # opacity 0
    ".off": False,  # wholly off the page
    ".clipped": False,  # 100x20, clip rect(0 0 0 0)
    ".hidden": False,  # 100x20, visibility:hidden
    ".cr-zero-area": False,  # clip rect(1px, 1px, 1px, 1px): a zero-area clip
    ".cr-clip-path": False,  # clip-path:inset(50%)
    ".cr-anc-clip": False,  # inside a 0x0 overflow:hidden parent
    ".cr-anc-opacity": False,  # inside an opacity:0 parent
    ".covered": False,  # under an opaque sibling with text
    ".cr-slider": False,  # an empty role=slider: a control
    ".role-btn-wrap": False,  # holds an empty role=button span: a control
    # Stated limits, the shortcut: line above _EMPTY_DISPLAY_JS: visible, refused all the same.
    ".pe-none": False,  # pointer-events:none
    ".glass": False,  # under a transparent layer
    ".below": False,  # outside the viewport
    "body": False,
    "html": False,
    ".nothing": False,  # counts 0
}


@pytest.fixture
async def page():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        try:
            ctx = await browser.new_context(viewport={"width": 1280, "height": 900})
            page_obj = await ctx.new_page()
            await page_obj.set_content(HTML, wait_until="domcontentloaded")
            yield page_obj
        finally:
            await browser.close()


async def test_only_the_empty_screen_is_an_empty_named_target(page):
    assert {sel: await empty_named_target(page, sel) for sel in EXPECTED} == EXPECTED


@pytest.mark.parametrize("sel, prop", [(".clipped", "clip"), (".hidden", "visibility")])
async def test_the_clip_and_the_visibility_rule_each_decide_alone(page, sel, prop):
    """Each row fails one rule only: without that one style property it is a target."""
    assert await empty_named_target(page, sel) is False
    await page.locator(sel).evaluate("(el, prop) => el.style.removeProperty(prop)", prop)
    assert await empty_named_target(page, sel) is True


@pytest.mark.parametrize(
    "sel, undo",
    [
        (".cr-zero-area", "el => el.style.removeProperty('clip')"),
        (".cr-clip-path", "el => el.style.removeProperty('clip-path')"),
        (".cr-anc-clip", "el => el.parentElement.style.removeProperty('overflow')"),
        (".cr-anc-opacity", "el => el.parentElement.style.removeProperty('opacity')"),
        (".covered", "el => el.nextElementSibling.remove()"),
        (".cr-slider", "el => el.removeAttribute('role')"),
        (".role-btn-wrap", "el => el.firstElementChild.removeAttribute('role')"),
        (".pe-none", "el => el.style.removeProperty('pointer-events')"),
        (".glass", "el => el.nextElementSibling.remove()"),
        (".below", "el => el.scrollIntoView()"),
    ],
)
async def test_each_refused_box_becomes_a_target_once_its_one_trick_is_undone(page, sel, undo):
    """The layout decides nothing else: undo the one trick and the box is a target."""
    assert await empty_named_target(page, sel) is False
    await page.locator(sel).evaluate(undo)
    assert await empty_named_target(page, sel) is True


async def _read(page, candidate):
    box = await page.locator(".screen").bounding_box()
    return await find_unique_locator_action(
        page=page,
        x=round(box["x"] + box["width"] / 2),
        y=round(box["y"] + box["height"] / 2),
        element_id="elem_6",
        element_description="calculator display screen",
        candidate_locator=candidate,
        action="get_text",
    )


async def test_the_empty_screen_ships_from_the_candidate_flagged_for_the_verifier(page):
    out = await _read(page, ".screen")

    assert out["found"] is True
    assert out["best_locator"] == ".screen"
    assert out["empty_named_read"] is True
    assert "evidence" not in out


async def test_a_display_that_shows_text_is_still_refused(page):
    out = await _read(page, ".said")

    assert out["found"] is False
    assert out["error_type"] == "NoElementEvidence"
    assert out["evidence"] == "none"
    assert "empty_named_read" not in out


async def test_the_verifier_is_told_the_screens_class_and_that_its_text_is_empty(page):
    screen = page.locator(".screen")

    told = await read_element_facts(screen, own=True)
    plain = await read_element_facts(screen)

    assert told["class"] == "screen"
    assert told["own_text"] == "(empty)"
    assert "text" not in told
    assert plain == await screen.evaluate(ELEMENT_FACTS_JS)  # own=False: the facts as before
    assert "class" not in plain
    assert "own_text" not in plain
    # the item's text and position speak of the neighbours (the calculator's buttons), not of the screen
    kept = {k: v for k, v in plain.items() if k not in ("item_text", "item_position")}
    assert told == {**kept, "class": "screen", "own_text": "(empty)"}


async def test_a_display_that_shows_text_is_not_told_it_is_empty(page):
    said = await read_element_facts(page.locator(".said"), own=True)

    assert said["text"] == "5"
    assert said["class"] == "said"
    assert "own_text" not in said

"""
Task 10 (E1) — stability-aware candidate ordering and payload marking,
exercised against real Chromium.

STEP 0 (element-data candidates):
- A session-generated id (``ext-gen1042``) must no longer beat a stable
  ``name=`` on the same element; the value-blind ordering emitted the id
  and never even tested the name (verified 2026-07-06 on this exact
  fixture shape).
- A volatile-only element is still returned — marked
  ``stability:"volatile"`` and ``step0_volatile``, never rejected (locked
  decision #3), so found=false cannot rise.
- Stable ids and bare all-digit ids (bench q01's ``id=880667900``) keep
  winning byte-identically — the narrowed digit rule regression guard.

Same conventions as test_text_first_identity.py: real headless Chromium,
static fixtures in ``locator_fixtures/``, marked integration.
"""

import logging
from pathlib import Path
from unittest.mock import patch

import pytest
from playwright.async_api import async_playwright

from browser_service.agent.actions import find_unique_locator_action
from browser_service.config import config
from browser_service.locators.smart_locator import (
    _generate_locators_from_element_data,
    find_unique_locator_at_coordinates,
)

pytestmark = pytest.mark.integration

FIXTURES_DIR = Path(__file__).parent / "locator_fixtures"


def _file_url(name: str) -> str:
    return (FIXTURES_DIR / name).resolve().as_uri()


@pytest.fixture
async def page():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        ctx = await browser.new_context(viewport={"width": 1280, "height": 900})
        page_obj = await ctx.new_page()
        await page_obj.goto(_file_url("stability_ids.html"))
        try:
            yield page_obj
        finally:
            await browser.close()


def _element_data(**overrides) -> dict:
    base = {
        "tagName": "input",
        "id": "",
        "name": "",
        "className": "",
        "ariaLabel": "",
        "placeholder": "",
        "title": "",
        "role": "",
        "dataTestId": "",
        "type": "",
        "xpath": "",
        "textContent": "",
    }
    base.update(overrides)
    return base


async def test_volatile_id_demoted_stable_name_wins(page):
    """id=ext-gen1042 + name=username on one input: the stable name must
    be emitted. Before Task 10 the id won on priority alone and the name
    was never even tested."""
    result = await _generate_locators_from_element_data(
        search_context=page,
        element_data=_element_data(
            id="ext-gen1042",
            name="username",
            placeholder="Enter username",
            type="text",
        ),
        element_id="elem_1",
        element_description="username field",
        page=page,
    )
    assert result is not None and result["found"] is True
    assert result["best_locator"] == '[name="username"]'
    assert result["stability"] == "stable"
    assert result["all_locators"][0]["stability"] == "stable"
    assert "step0_volatile" not in result


async def test_volatile_only_element_returned_marked(page):
    """A button whose ONLY usable attribute is a framework id is still
    returned (found=true) — marked volatile, never hard-rejected
    (locked decision #3)."""
    result = await _generate_locators_from_element_data(
        search_context=page,
        element_data=_element_data(
            tagName="button",
            id="ext-gen2001",
            textContent="Refresh grid",
        ),
        element_id="elem_2",
        element_description="refresh button",
        page=page,
    )
    assert result is not None and result["found"] is True
    assert result["best_locator"] == "#ext-gen2001"
    assert result["stability"] == "volatile"
    assert result["all_locators"][0]["stability"] == "volatile"
    # actions.py reads this mark to run its one second pass (d23 #ui-id-6).
    assert result["step0_volatile"] is True


async def test_stable_id_still_wins(page):
    """Hand-authored id beats name exactly as before — no behavior change
    on healthy traffic."""
    result = await _generate_locators_from_element_data(
        search_context=page,
        element_data=_element_data(
            id="save_button",
            name="save",
            type="text",
        ),
        element_id="elem_3",
        element_description="save field",
        page=page,
    )
    assert result is not None and result["found"] is True
    assert result["best_locator"] == "#save_button"
    assert result["stability"] == "stable"


async def test_end_to_end_volatile_id_loses_to_name(page):
    """The target has NO accessible name (no label, placeholder or aria), and the element data names
    nothing: the DOM is read at (x, y) — id=ext-gen3003 AND name=payload_ref. The emitted locator must
    be the stable name, stability reported in the payload."""
    box = await page.locator("#ext-gen3003").bounding_box()
    x = box["x"] + box["width"] / 2
    y = box["y"] + box["height"] / 2

    result = await find_unique_locator_at_coordinates(
        page=page,
        x=x,
        y=y,
        element_id="elem_step3",
        element_description="unnamed entry widget",
        expected_text=None,
        element_data={"tagName": "input"},
    )
    assert result["found"] is True
    assert result["best_locator"] == '[name="payload_ref"]'
    assert result["stability"] == "stable"


async def test_bare_digit_id_stays_stable(page):
    """The q01 GitHub shape: id=880667900 is a database id, empirically
    session-stable (bench 3/3). The narrowed digit rule must not demote it."""
    result = await _generate_locators_from_element_data(
        search_context=page,
        element_data=_element_data(
            tagName="a",
            id="880667900",
            textContent="my-repo",
        ),
        element_id="elem_4",
        element_description="first pinned repository link",
        page=page,
    )
    assert result is not None and result["found"] is True
    assert result["best_locator"] == '[id="880667900"]'
    assert result["stability"] == "stable"


# --- bs #58: framework counters in every id segment (real find_unique_locator_action) ---


ICON = "<i class='icon'></i>"
TARGET = "<i class='icon' data-t></i>"
BOXES = (
    f"<section class='box'><p>a</p>{TARGET}</section>"
    f"<section class='box'><p>b</p>{ICON}{ICON}</section>"
)


@pytest.mark.parametrize(
    "body, with_number",
    [
        # its place among its brothers is another element's place in the page
        (f"<section>{ICON}{ICON}</section><section>{ICON}{TARGET}</section>", False),
        (f"<section>{ICON}{ICON}</section><section>{ICON}{TARGET}</section>", True),
        # the first of its class is another element
        (f"<section><p>a</p><p>b</p><p>c</p>{ICON}<p>d</p>{TARGET}</section>", False),
        (f"<section><p>a</p><p>b</p><p>c</p>{ICON}<p>d</p>{TARGET}</section>", True),
        # its place among all children of a box is another place among the box's icons
        (BOXES, False),
        (BOXES, True),
        # a guess would hit here, by luck
        (f"<section>{ICON}{TARGET}</section>", False),
        (f"<section>{ICON}{TARGET}</section>", True),
    ],
)
async def test_a_place_in_the_page_is_never_guessed(page, body, with_number):
    """An icon with nothing but a class it shares. Without the agent's element number it is not found, and the
    agent reads why; with the number, and no text sent along, its own path ships."""
    await page.set_content(
        "<style>i{display:inline-block;width:24px;height:24px}</style>" + body,
    )
    target = page.locator("[data-t]")
    box = await target.bounding_box()
    path = await target.evaluate(
        """e => { window.meant = e; e.removeAttribute('data-t');
          const brothers = [...e.parentElement.children].filter(c => c.localName === 'i');
          const boxes = [...document.body.children].filter(c => c.localName === 'section');
          return `html/body/section[${boxes.indexOf(e.parentElement) + 1}]/i[${brothers.indexOf(e) + 1}]`; }"""
    )
    result = await find_unique_locator_at_coordinates(
        page=page,
        x=box["x"] + 12,
        y=box["y"] + 12,
        element_id="elem_1",
        element_description="the bell picture",
        element_data=_element_data(tagName="i", className="icon", xpath=path)
        if with_number
        else None,
        action="click",
    )
    if with_number:
        assert await page.locator(result["best_locator"]).evaluate("e => e === window.meant")
    else:
        assert result["found"] is False and result["best_locator"] is None
        assert "a point alone does not name it. Send its element_index if" in result["error"]


@pytest.fixture
def action_fit_on():
    with patch.object(config.locator, "enable_action_fit", True):
        yield


@pytest.fixture
async def blank_page():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page_obj = await browser.new_page(viewport={"width": 1280, "height": 900})
        try:
            yield page_obj
        finally:
            await browser.close()


async def _locate(page, selector, element_data, **kwargs):
    box = await page.locator(selector).bounding_box()
    return await find_unique_locator_action(
        x=box["x"] + box["width"] / 2,
        y=box["y"] + box["height"] / 2,
        element_id="elem_1",
        page=page,
        element_data=element_data,
        **kwargs,
    )


async def test_jsf_counter_id_is_detected_volatile_and_replaced(blank_page, action_fit_on, caplog):
    """The t1 repro: a JSF id (j_idt45) and its twin name are both counters, so STEP 0 answers ``#j_idt45``
    labelled volatile; the second pass (d23) then ships ``text="Save"``, stable and the same element."""
    caplog.set_level(logging.INFO, logger="browser_service.agent.actions")
    await blank_page.set_content(
        '<form><button id="j_idt45" name="j_idt45" type="button">Save</button>'
        '<button id="j_idt46" name="j_idt46" type="button">Delete</button></form>'
    )
    r = await _locate(
        blank_page,
        "#j_idt45",
        {"tagName": "button", "id": "j_idt45", "name": "j_idt45", "type": "button"},
        element_description="Save button",
        expected_text="Save",
        action="click",
    )
    assert r["best_locator"] == 'role=button[name="Save"]'
    assert r["stability"] == "stable"
    # The pass runs only on a STEP 0 answer marked volatile, so this line proves #j_idt45 was detected volatile.
    replaced = [m for m in caplog.messages if "volatile-step0-replaced" in m]
    assert len(replaced) == 1 and "replaces '#j_idt45'" in replaced[0]


async def test_hand_written_id_stays_stable(blank_page, action_fit_on):
    await blank_page.set_content(
        '<form><button id="saveBtn" name="save" type="button">Save</button>'
        '<button id="delBtn" name="delete" type="button">Delete</button></form>'
    )
    r = await _locate(
        blank_page,
        "#saveBtn",
        {"tagName": "button", "id": "saveBtn", "name": "save", "type": "button"},
        element_description="Save button",
        expected_text="Save",
        action="click",
    )
    assert r["best_locator"] == "#saveBtn"
    assert r["stability"] == "stable"


async def test_read_step_keeps_todays_address_and_labels_it_volatile(blank_page, action_fit_on):
    """D2: the read gate scores its tokens with segments=False, so an all-generated page still ships today's
    [id="j_idt5:j_idt30"] read address (no positional trade) — only the label changes to volatile."""
    await blank_page.set_content(
        '<form id="j_idt5"><div id="j_idt5:j_idt28"><span id="j_idt5:j_idt30">Order 1234 confirmed</span>'
        '<span id="j_idt5:j_idt31">Status</span></div></form>'
    )
    r = await _locate(
        blank_page,
        '[id="j_idt5:j_idt30"]',
        {
            "xpath": "/html[1]/body[1]/form[1]/div[1]/span[1]",
            "tagName": "span",
            "id": "j_idt5:j_idt30",
            "textContent": "Order 1234 confirmed",
        },
        element_description="order confirmation",
        expected_text="Order 1234 confirmed",
        candidate_locator='text="Order 1234 confirmed"',
        action="get_text",
    )
    assert r["best_locator"] == '[id="j_idt5:j_idt30"]'
    assert r["stability"] == "volatile"

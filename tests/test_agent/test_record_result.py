"""
What the record tier puts on an element's result (agent/record_tier.py ``apply_record_result``) and
how the orchestrator keeps an option refusal final (agent/registration.py ``_do_interaction``).

Pages are the record tier's own fixture (``record_tier_dropdowns.html?shape=<key>``): the tests act on
``#ship``, whose shown text is "Choose" before a pick and the option after it.
"""

from pathlib import Path
from unittest.mock import patch

import pytest
from playwright.async_api import async_playwright

from browser_service.agent.record_tier import apply_record_result, holds_old_text
from browser_service.agent.registration import _do_interaction

pytestmark = pytest.mark.integration

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "test_locators" / "locator_fixtures"
OPENER = "#ship"
FRAME = 'iframe[id="app-frame"]'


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


async def _open(page, shape: str, name: str = "record_tier_dropdowns.html"):
    await page.goto((FIXTURES_DIR / name).resolve().as_uri() + f"?shape={shape}", wait_until="load")
    await page.locator(OPENER).wait_for(state="attached")


async def _pick(page, shape: str, value: str, record_out: dict, locator: str = OPENER):
    """Run the orchestrator for a select step on #ship, as the production call site does."""
    await _open(page, shape)
    refused: set = set()
    performed: set = set()
    out = await _do_interaction(
        None,
        page,
        locator,
        "elem_1",
        None,
        {"elem_1": {"action": "select", "value": value}},
        performed,
        record_out=record_out,
        refused_actions=refused,
    )
    return out, performed, refused


def _result(best: str, entries: list[str]) -> dict:
    return {
        "element_id": "elem_1",
        "found": True,
        "best_locator": best,
        "all_locators": [{"locator": e} for e in entries],
    }


async def test_recorded_fields(page):
    record_out: dict = {}
    await _pick(page, "exact", "Germany", record_out)
    result = _result(OPENER, [OPENER])

    await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["option_locator"] == record_out["option_locator"]
    assert result["option_typed"] is False
    assert result["read_locator"] == OPENER  # proved on the page after the pick
    assert result["found"] is True and "record_tier" not in result


async def test_read_locator_drops_old_text(page):
    record_out: dict = {}
    await _pick(page, "exact", "Germany", record_out)
    result = _result('text="Choose" >> #ship', ['text="Choose" >> #ship', '[id="ship"]'])

    await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["read_locator"] == '[id="ship"]'


async def test_read_locator_uses_the_opener_seen_before_the_pick(page):
    """The old locator no longer resolves once the widget shows the pick: the node the tier clicked
    (handed over in record_out) is what a candidate must land on."""
    record_out: dict = {}
    await _pick(page, "exact", "Germany", record_out, locator=OPENER)
    old = page.locator("#ship", has_text="Choose")
    assert await old.count() == 0
    result = _result('#ship:has-text("Choose")', ['#ship:has-text("Choose")', '[id="ship"]'])

    await apply_record_result(result, record_out, page, old)

    assert result["read_locator"] == '[id="ship"]'


async def test_read_locator_falls_back_to_the_field_name_then_the_id(page):
    record_out: dict = {}
    await _pick(page, "exact", "Germany", record_out)
    result = _result('text="Choose" >> #ship', ['text="Choose" >> #ship'])

    await apply_record_result(result, record_out, page, page.locator(OPENER))
    assert result["read_locator"] == 'role=combobox[name="Shipping country"]'

    record_out["field_name"] = ""
    result = _result('text="Choose" >> #ship', ['text="Choose" >> #ship'])
    await apply_record_result(result, record_out, page, page.locator(OPENER))
    assert result["read_locator"] == '[id="ship"]'  # a stable id


async def test_read_locator_none_proven(page):
    record_out: dict = {}
    await _pick(page, "exact", "Germany", record_out)
    record_out["field_name"] = ""
    result = _result('text="Choose" >> #ship', ['text="Choose" >> #ship'])

    with patch("browser_service.agent.record_tier.score_stability", return_value="volatile"):
        await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["read_locator"] == ""


async def test_read_locator_never_lands_on_another_widget(page):
    """Two fields share a name-less locator: count 2 is not proof, so nothing is shipped."""
    record_out: dict = {}
    await _pick(page, "exact", "Germany", record_out)
    record_out["field_name"] = ""
    result = _result('text="Choose" >> #ship', ['text="Choose" >> #ship', "div.box"])

    with patch("browser_service.agent.record_tier.score_stability", return_value="volatile"):
        await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["read_locator"] == ""


async def test_read_locator_in_a_frame_is_frame_prefixed(page):
    await page.goto(
        (FIXTURES_DIR / "record_tier_dropdowns_frame.html").resolve().as_uri() + "?shape=exact",
        wait_until="load",
    )
    root = page.frame_locator(FRAME)
    await root.locator(OPENER).wait_for(state="attached")
    refused: set = set()
    record_out: dict = {}
    await _do_interaction(
        None,
        page,
        f'{FRAME} >>> #ship:has-text("Choose")',
        "elem_1",
        None,
        {"elem_1": {"action": "select", "value": "Germany"}},
        set(),
        iframe_context=FRAME,
        record_out=record_out,
        refused_actions=refused,
    )
    result = _result(
        f'{FRAME} >>> #ship:has-text("Choose")',
        [f'{FRAME} >>> #ship:has-text("Choose")', f'{FRAME} >>> [id="ship"]'],
    )
    result["iframe_context"] = FRAME

    await apply_record_result(result, record_out, root, root.locator(OPENER))

    assert result["option_locator"].startswith(f"{FRAME} >>> ")
    assert result["read_locator"] == f'{FRAME} >>> [id="ship"]'


@pytest.mark.parametrize(
    "shape, value, outcome, error",
    [
        pytest.param(
            "exact",
            "Atlantis",
            "option_missing",
            "option not shown in the list the click opened",
            id="missing",
        ),
        pytest.param("disabled-attr", "Germany", "option_disabled", "option is disabled", id="dis"),
    ],
)
async def test_refusal_fields(page, shape, value, outcome, error):
    record_out: dict = {}
    (note, status, _, _), _, _ = await _pick(page, shape, value, record_out)
    result = _result(OPENER, [OPENER])

    await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert status == "auto_failed"
    assert result["found"] is False and result["record_tier"] == outcome
    assert result["error"] == error
    assert "option_locator" not in result and "read_locator" not in result
    assert "next element" in note and value not in note


async def test_refused_element_not_retried(page):
    """A later call for a refused element clicks nothing: a retry can never fall through to Tier 2."""
    record_out: dict = {}
    _, performed, refused = await _pick(page, "exact", "Atlantis", record_out)
    assert refused == {"elem_1"} and performed == set()
    picks_before = await page.evaluate("() => window.__picks")

    out = await _do_interaction(
        None,
        page,
        OPENER,
        "elem_1",
        None,
        {"elem_1": {"action": "select", "value": "Germany"}},
        performed,
        refused_actions=refused,
    )

    assert out[1] == "not_applicable"
    assert await page.evaluate("() => window.__picks") == picks_before == []
    assert await page.evaluate("() => window.__listOpen()") is False  # the opener was not clicked


@pytest.mark.parametrize(
    "locator, shown, expected",
    [
        ('text="Polygon"', "Polygon", True),
        ("text=Polygon >> #x", "Polygon", True),
        ("text='Polygon'", "Polygon ▾", True),
        ('text="Please select a coun"', "Please select a country", True),  # bs's 20-char text=
        ('#x:has-text("Polygon")', "Polygon ▾", True),
        ('#x:text("polygon")', "Polygon", True),  # case-folded
        ('#x:text-is("Poly  gon")', "Poly gon", True),  # whitespace-collapsed
        ('text="Choose" >> #ship', "Choose", True),
        ('[id="qty-1"]', "1", False),  # an attribute value is never text
        ('[data-text="Polygon"]', "Polygon", False),
        ('role=combobox[name="Polygon"]', "Polygon", False),
        ('text="Other"', "Polygon", False),
        ('text="Polygon"', "", False),
        ('text=""', "Polygon", False),
        ("#plain", "Polygon", False),
    ],
)
def test_holds_old_text(locator, shown, expected):
    assert holds_old_text(locator, shown) is expected


async def test_a_text_free_best_that_still_lands_is_the_read_locator(page):
    record_out: dict = {}
    await _pick(page, "exact", "Germany", record_out)
    result = _result(OPENER, [OPENER])

    await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["read_locator"] == OPENER


async def test_the_short_shown_value_in_an_id_is_no_trigger_and_no_obstacle(page):
    """shown "1" and `[id="qty-1"]`: the old string test refused every candidate here."""
    record_out: dict = {}
    await _pick(page, "exact", "Germany", record_out)
    await page.evaluate("() => { document.getElementById('ship').id = 'qty-1'; }")
    record_out["shown_before"] = "1"
    result = _result('[id="qty-1"]', ['[id="qty-1"]'])

    await apply_record_result(result, record_out, page, page.locator('[id="qty-1"]'))

    assert result["read_locator"] == '[id="qty-1"]'
    assert result["option_locator"]


async def test_a_best_named_by_the_old_shown_value_is_never_the_read_locator(page):
    """The "Age Ten" shape: the box's accessible name is label + shown value, so the best
    `role=combobox[name="Shipping country Choose"]` stops resolving after the pick."""
    record_out: dict = {}
    await _pick(page, "selflabel", "Germany", record_out)
    old = 'role=combobox[name="Shipping country Choose"]'
    assert await page.locator(old).count() == 0
    result = _result(old, [old, '[id="ship"]'])

    await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["read_locator"] == '[id="ship"]'


async def test_an_opener_the_pick_replaces_accepts_a_text_free_id_on_the_new_node(page):
    record_out: dict = {}
    await _pick(page, "replace", "Germany", record_out)
    assert await page.evaluate("() => !!document.getElementById('ship').isConnected") is True
    assert await record_out["opener_handle"].evaluate("e => e.isConnected") is False
    result = _result('[id="ship"]', ['[id="ship"]'])

    await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["read_locator"] == '[id="ship"]'


async def test_an_opener_the_pick_replaces_rejects_a_candidate_that_still_holds_the_old_text(page):
    record_out: dict = {}
    await _pick(page, "replace", "Germany", record_out)
    old = '#ship-old:has-text("Choose")'  # the old text kept in a hidden element: counts 1
    assert await page.locator(old).count() == 1
    result = _result(old, [old, '[id="ship"]'])

    await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["read_locator"] == '[id="ship"]'


async def test_an_opener_the_pick_replaces_with_only_an_old_text_candidate_proves_nothing(page):
    record_out: dict = {}
    await _pick(page, "replace", "Germany", record_out)
    record_out["field_name"] = ""
    old = '#ship-old:has-text("Choose")'
    result = _result(old, [old])

    with patch("browser_service.agent.record_tier.score_stability", return_value="volatile"):
        await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["read_locator"] == ""

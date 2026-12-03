"""
What the record tier puts on an element's result (agent/record_tier.py ``apply_record_result``) and
how the orchestrator keeps an option refusal final (agent/registration.py ``_do_interaction``).

Pages are the record tier's own fixture (``record_tier_dropdowns.html?shape=<key>``): the tests act on
``#ship``, whose shown text is "Choose" before a pick and the option after it.
"""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from playwright.async_api import async_playwright

from browser_service.agent.record_tier import _own_counts, apply_record_result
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

    await apply_record_result(result, record_out, root, root.locator(OPENER), FRAME)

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


# The pick REPLACES the opener node (fixture shape ``replace``): "counts exactly 1" is no proof the
# locator is for this field, so only the combobox name and a stable id are accepted.


async def _replaced(page, best, entries, field_name="Shipping country"):
    record_out: dict = {}
    await _pick(page, "replace", "Germany", record_out)
    assert await record_out["opener_handle"].evaluate("e => e.isConnected") is False
    record_out["field_name"] = field_name
    result = _result(best, entries)
    await apply_record_result(result, record_out, page, page.locator(OPENER))
    return result, record_out


@pytest.mark.parametrize(
    "other",
    [
        pytest.param("div.box:has-text('Choose')", id="class"),
        pytest.param('xpath=//div[contains(text(), "Choose")]', id="xpath-contains-text"),
    ],
)
async def test_a_replaced_opener_never_ships_a_locator_that_lands_on_another_widget(page, other):
    """#country still shows "Choose": both candidates count 1 there and are neither a name nor an id."""
    result, _ = await _replaced(page, other, [other], field_name="")
    assert await page.locator(other).count() == 1  # the OTHER widget
    assert result["read_locator"] == '[id="ship"]'  # only the safe list: the stable id

    with patch("browser_service.agent.record_tier.score_stability", return_value="volatile"):
        result, record_out = await _replaced(page, other, [other], field_name="")
    assert result["read_locator"] == ""
    assert record_out["read_refused"] is True


async def test_a_replaced_opener_accepts_the_combobox_name(page):
    result, _ = await _replaced(page, "div.box", ["div.box"])
    assert result["read_locator"] == 'role=combobox[name="Shipping country"]'


async def test_a_replaced_opener_accepts_a_stable_id_on_the_new_node(page):
    result, _ = await _replaced(page, '[id="ship"]', ['[id="ship"]'], field_name="")
    assert result["read_locator"] == '[id="ship"]'


async def test_a_replaced_opener_with_a_volatile_id_and_no_field_name_proves_nothing(page):
    with patch("browser_service.agent.record_tier.score_stability", return_value="volatile"):
        result, record_out = await _replaced(page, '[id="ship"]', ['[id="ship"]'], field_name="")
    assert result["read_locator"] == ""
    assert record_out["read_refused"] is True


async def test_a_replaced_opener_in_a_frame_gets_the_prefixed_name(page):
    await page.goto(
        (FIXTURES_DIR / "record_tier_dropdowns_frame.html").resolve().as_uri() + "?shape=replace",
        wait_until="load",
    )
    root = page.frame_locator(FRAME)
    await root.locator(OPENER).wait_for(state="attached")
    record_out: dict = {}
    await _do_interaction(
        None,
        page,
        f"{FRAME} >>> #ship",
        "elem_1",
        None,
        {"elem_1": {"action": "select", "value": "Germany"}},
        set(),
        iframe_context=FRAME,
        record_out=record_out,
        refused_actions=set(),
    )
    result = _result(f"{FRAME} >>> div.box", [f"{FRAME} >>> div.box"])

    await apply_record_result(result, record_out, root, root.locator(OPENER), FRAME)

    assert result["read_locator"] == f'{FRAME} >>> role=combobox[name="Shipping country"]'


async def test_a_replaced_opener_never_takes_a_name_that_only_became_unique(page):
    """Two comboboxes are named "Country" before the pick. The other one goes away afterwards, so the
    name counts 1 now, but it counted 2 before: it is no proof of this field. The stable id still is."""
    record_out: dict = {}
    await _pick(page, "replace-dup", "Germany", record_out)
    assert record_out["field_name"] == "Country"
    await page.evaluate("() => document.getElementById('country').remove()")
    assert await page.locator('role=combobox[name="Country"]').count() == 1
    result = _result("div.box", ["div.box"])

    await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["read_locator"] == '[id="ship"]'


async def test_a_replaced_opener_with_no_count_from_before_the_pick_accepts_nothing(page):
    record_out: dict = {}
    await _pick(page, "replace", "Germany", record_out)
    record_out.pop("own_counts")
    result = _result("div.box", ["div.box"])

    await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["read_locator"] == ""


# Fixture shape ``replace-button``: the opener is a <button aria-label="Country"> that the pick replaces, and
# the OTHER field is a combobox also named "Country". That name counts 1 before and after the pick, on #country.


async def test_a_replaced_button_never_takes_another_fields_combobox_name(page):
    with patch("browser_service.agent.record_tier.score_stability", return_value="volatile"):
        record_out: dict = {}
        await _pick(page, "replace-button", "Germany", record_out)
        assert await record_out["opener_handle"].evaluate("e => e.isConnected") is False
        assert record_out["field_name"] == "Country"
        assert await page.locator('role=combobox[name="Country"]').count() == 1  # #country
        result = _result("button.box", ["button.box"])

        await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["read_locator"] == ""  # and no stable id: nothing is proved


async def test_a_replaced_button_with_a_stable_id_ships_the_id(page):
    record_out: dict = {}
    await _pick(page, "replace-button", "Germany", record_out)
    result = _result("button.box", ["button.box"])

    await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["read_locator"] == '[id="ship"]'
    # before the click the name's one match was #country (0: no proof), the id's was the opener (1)
    assert record_out["own_counts"] == {'role=combobox[name="Country"]': 0, '[id="ship"]': 1}


async def test_the_count_before_the_click_disposes_the_opener_handle_it_takes(page):
    await _open(page, "replace-button")
    real = page.locator(OPENER)
    taken = []

    async def element_handle(**kwargs):
        taken.append(await real.element_handle(**kwargs))
        return taken[0]

    opener = MagicMock()
    opener.element_handle = element_handle

    counts = await _own_counts(page, opener, "Country", "ship")

    assert counts == {'role=combobox[name="Country"]': 0, '[id="ship"]': 1} and len(taken) == 1
    with pytest.raises(Exception):
        await taken[0].evaluate("e => e.tagName")


async def test_no_opener_handle_means_no_count_before_the_click(page):
    """Both candidates count 1 here; without the opener's handle neither is tied to it, so neither is kept."""
    await _open(page, "replace-button")
    opener = MagicMock()
    opener.element_handle = AsyncMock(side_effect=RuntimeError)

    assert await _own_counts(page, opener, "Country", "ship") == {}


async def test_the_handle_the_read_locator_acquires_itself_is_disposed(page):
    """No handle from before the pick: the opener's own is fetched, used, and not left behind."""
    record_out: dict = {}
    await _pick(page, "exact", "Germany", record_out)
    await record_out.pop("opener_handle").dispose()
    acquired = []
    real = page.locator(OPENER)

    async def element_handle(**kwargs):
        acquired.append(await real.element_handle(**kwargs))
        return acquired[0]

    opener = MagicMock(wraps=real)
    opener.element_handle = element_handle
    result = _result(OPENER, [OPENER])

    await apply_record_result(result, record_out, page, opener)

    assert result["read_locator"] == OPENER and len(acquired) == 1
    with pytest.raises(Exception):
        await acquired[0].evaluate("e => e.tagName")


@pytest.mark.parametrize(
    "value", ["\N{SOFT HYPHEN}", "\N{ZERO WIDTH SPACE}", "\N{ZERO WIDTH SPACE}\N{SOFT HYPHEN} "]
)
async def test_a_value_of_invisible_characters_never_runs_the_tier(page, value):
    """Normalised the way Playwright's text engines do, such a value is empty: it would match every empty element."""
    with patch(
        "browser_service.agent.registration._record_tier_step",
        new=AsyncMock(return_value=(None, None)),
    ) as tier:
        await _pick(page, "exact", "Germany", {})  # control: a real value does reach the tier
        tier.assert_awaited_once()
        tier.reset_mock()

        await _pick(page, "exact", value, {})

        tier.assert_not_awaited()

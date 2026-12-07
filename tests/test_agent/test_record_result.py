"""
What the record tier puts on an element's result (agent/record_tier.py ``apply_record_result``) and
how the orchestrator keeps an option refusal final (agent/registration.py ``_do_interaction``).

Pages are the record tier's own fixture (``record_tier_dropdowns.html?shape=<key>``): the tests act on
``#ship``, whose shown text is "Choose" before a pick and the option after it.

A read locator ships only when, after the pick, it shows the chosen value, did not show it before the
opener click (unless it already showed it and no other option, and it is not the picked option), and
neither its read nor all its text shows another option.
"""

from contextlib import nullcontext
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from playwright.async_api import async_playwright

from browser_service.agent.record_tier import (
    ALL_TEXT_JS,
    READ_JS,
    _own_counts,
    _reads_before,
    apply_record_result,
    hidden_select_widget,
    select_text,
    shows,
    shows_other,
)
from browser_service.agent.registration import _do_interaction
from browser_service.locators.frame_locator import strip_frame
from browser_service.locators.stability import classify_locator

pytestmark = pytest.mark.integration

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "test_locators" / "locator_fixtures"
OPENER = "#ship"
FRAME = 'iframe[id="app-frame"]'
TEXT_OPENER = 'text="Polygon" >> visible=true >> nth=1'
BASE = ["India", "Canada", "Germany", "Brazil"]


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


async def _open(page, shape: str, name: str = "record_tier_dropdowns.html", opener: str = OPENER):
    await page.goto((FIXTURES_DIR / name).resolve().as_uri() + f"?shape={shape}", wait_until="load")
    await page.locator(opener).wait_for(state="attached")


async def _tier(
    page,
    locator: str,
    value: str,
    record_out: dict,
    listed: list[str] | None = None,
    iframe_context: str | None = None,
):
    """Run the orchestrator for a select step, as the production call site does: its read candidates
    (``listed``, in-frame strings; default the opener's own locator) go in ``record_out["read_listed"]``."""
    refused: set = set()
    performed: set = set()
    record_out.setdefault(
        "read_listed", [strip_frame(locator, iframe_context)] if listed is None else list(listed)
    )
    out = await _do_interaction(
        None,
        page,
        locator,
        "elem_1",
        None,
        {"elem_1": {"action": "select", "value": value}},
        performed,
        iframe_context=iframe_context,
        record_out=record_out,
        refused_actions=refused,
    )
    return out, performed, refused


async def _pick(
    page,
    shape: str,
    value: str,
    record_out: dict,
    locator: str = OPENER,
    listed: list[str] | None = None,
):
    """Open ``shape`` and run a select step on ``locator`` (#ship by default)."""
    await _open(page, shape, opener=locator)
    return await _tier(page, locator, value, record_out, listed)


async def _read(root, locator: str):
    """What Browser's ``Get Text`` reads on ``locator`` now."""
    return await root.locator(locator).evaluate(READ_JS)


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
    listed = ['text="Choose" >> #ship', '[id="ship"]']
    await _pick(page, "exact", "Germany", record_out, listed=listed)
    result = _result('text="Choose" >> #ship', ['text="Choose" >> #ship', '[id="ship"]'])

    await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["read_locator"] == '[id="ship"]'


async def test_read_locator_uses_the_opener_seen_before_the_pick(page):
    """The old locator no longer resolves once the widget shows the pick: the node the tier clicked
    (handed over in record_out) is what a candidate must land on."""
    record_out: dict = {}
    listed = ['#ship:has-text("Choose")', '[id="ship"]']
    await _pick(page, "exact", "Germany", record_out, locator=OPENER, listed=listed)
    old = page.locator("#ship", has_text="Choose")
    assert await old.count() == 0
    result = _result('#ship:has-text("Choose")', ['#ship:has-text("Choose")', '[id="ship"]'])

    await apply_record_result(result, record_out, page, old)

    assert result["read_locator"] == '[id="ship"]'


async def test_read_locator_falls_back_to_the_field_name_then_the_id(page):
    record_out: dict = {}
    await _pick(page, "exact", "Germany", record_out, listed=['text="Choose" >> #ship'])
    result = _result('text="Choose" >> #ship', ['text="Choose" >> #ship'])

    await apply_record_result(result, record_out, page, page.locator(OPENER))
    assert result["read_locator"] == 'role=combobox[name="Shipping country"]'

    # a field with no name (plain kind): its own list is the stable id alone
    record_out = {}
    await _pick(page, "disabled-class", "Canada", record_out, listed=['text="Choose" >> #ship'])
    assert record_out["field_name"] == ""
    result = _result('text="Choose" >> #ship', ['text="Choose" >> #ship'])
    await apply_record_result(result, record_out, page, page.locator(OPENER))
    assert result["read_locator"] == '[id="ship"]'  # a stable id


async def test_read_locator_none_proven(page):
    """The widget shows a code, not the chosen text: no candidate shows the value, so none ships."""
    record_out: dict = {}
    await _pick(page, "exact", "Germany", record_out)
    await page.locator(OPENER).evaluate("e => { e.textContent = 'DE'; }")
    result = _result(OPENER, [OPENER])

    await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["read_locator"] == ""
    assert "read_stability" not in result and "read_source" not in record_out


async def test_read_locator_never_lands_on_another_widget(page):
    """Two fields share a name-less locator: count 2 is not proof; the field's own name is next."""
    record_out: dict = {}
    await _pick(page, "exact", "Germany", record_out, listed=['text="Choose" >> #ship', "div.box"])
    assert await page.locator("div.box").count() == 2
    result = _result('text="Choose" >> #ship', ['text="Choose" >> #ship', "div.box"])

    await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["read_locator"] == 'role=combobox[name="Shipping country"]'


async def test_read_locator_in_a_frame_is_frame_prefixed(page):
    await page.goto(
        (FIXTURES_DIR / "record_tier_dropdowns_frame.html").resolve().as_uri() + "?shape=exact",
        wait_until="load",
    )
    root = page.frame_locator(FRAME)
    await root.locator(OPENER).wait_for(state="attached")
    record_out: dict = {}
    await _tier(
        page,
        f'{FRAME} >>> #ship:has-text("Choose")',
        "Germany",
        record_out,
        listed=['#ship:has-text("Choose")', '[id="ship"]'],
        iframe_context=FRAME,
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
    await _open(page, "exact")
    await page.evaluate("() => { document.getElementById('ship').id = 'qty-1'; }")
    await _tier(page, '[id="qty-1"]', "Germany", record_out)
    record_out["shown_before"] = "1"
    result = _result('[id="qty-1"]', ['[id="qty-1"]'])

    await apply_record_result(result, record_out, page, page.locator('[id="qty-1"]'))

    assert result["read_locator"] == '[id="qty-1"]'
    assert result["option_locator"]


async def test_a_best_named_by_the_old_shown_value_is_never_the_read_locator(page):
    """The "Age Ten" shape: the box's accessible name is label + shown value, so the best
    `role=combobox[name="Shipping country Choose"]` stops resolving after the pick."""
    record_out: dict = {}
    old = 'role=combobox[name="Shipping country Choose"]'
    await _pick(page, "selflabel", "Germany", record_out, listed=[old, '[id="ship"]'])
    assert await page.locator(old).count() == 0
    result = _result(old, [old, '[id="ship"]'])

    await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["read_locator"] == '[id="ship"]'


# The pick REPLACES the opener node (fixture shape ``replace``): "counts exactly 1" is no proof the
# locator is for this field, so only the combobox name and a stable id are accepted.


async def _replaced(page, best, entries, field_name="Shipping country"):
    record_out: dict = {}
    await _pick(page, "replace", "Germany", record_out, listed=[best, *entries])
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
    await _tier(
        page, f"{FRAME} >>> #ship", "Germany", record_out, listed=["div.box"], iframe_context=FRAME
    )
    result = _result(f"{FRAME} >>> div.box", [f"{FRAME} >>> div.box"])

    await apply_record_result(result, record_out, root, root.locator(OPENER), FRAME)

    assert result["read_locator"] == f'{FRAME} >>> role=combobox[name="Shipping country"]'


async def test_a_replaced_opener_never_takes_a_name_that_only_became_unique(page):
    """Two comboboxes are named "Country" before the pick. The other one goes away afterwards, so the
    name counts 1 now, but it counted 2 before: it is no proof of this field. The stable id still is."""
    record_out: dict = {}
    await _pick(page, "replace-dup", "Germany", record_out, listed=["div.box"])
    assert record_out["field_name"] == "Country"
    await page.evaluate("() => document.getElementById('country').remove()")
    assert await page.locator('role=combobox[name="Country"]').count() == 1
    result = _result("div.box", ["div.box"])

    await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["read_locator"] == '[id="ship"]'


async def test_a_replaced_opener_with_no_count_from_before_the_pick_accepts_nothing(page):
    record_out: dict = {}
    await _pick(page, "replace", "Germany", record_out, listed=["div.box"])
    record_out.pop("own_counts")
    result = _result("div.box", ["div.box"])

    await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["read_locator"] == ""


# Fixture shape ``replace-button``: the opener is a <button aria-label="Country"> that the pick replaces, and
# the OTHER field is a combobox also named "Country". That name counts 1 before and after the pick, on #country.


async def test_a_replaced_button_never_takes_another_fields_combobox_name(page):
    with patch("browser_service.agent.record_tier.score_stability", return_value="volatile"):
        record_out: dict = {}
        await _pick(page, "replace-button", "Germany", record_out, listed=["button.box"])
        assert await record_out["opener_handle"].evaluate("e => e.isConnected") is False
        assert record_out["field_name"] == "Country"
        assert await page.locator('role=combobox[name="Country"]').count() == 1  # #country
        result = _result("button.box", ["button.box"])

        await apply_record_result(result, record_out, page, page.locator(OPENER))

    assert result["read_locator"] == ""  # and no stable id: nothing is proved


async def test_a_replaced_button_with_a_stable_id_ships_the_id(page):
    record_out: dict = {}
    await _pick(page, "replace-button", "Germany", record_out, listed=["button.box"])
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


# --- the allowlist: shows the choice, changed with the pick, shows no other option ---


async def _apply(page, record_out: dict, best: str = OPENER) -> dict:
    result = _result(best, [best])
    await apply_record_result(result, record_out, page, page.locator(best))
    return result


async def test_value_only_opener_gets_the_nodes_position_read(page):
    """dd03's shape: three id-less widgets show "Polygon"; the opener (the second) is reachable only by its
    old text, which after the pick lands on the third. Only the node itself, by position, reads the choice."""
    record_out: dict = {}
    await _pick(page, "textonly3", "Triangle", record_out, locator=TEXT_OPENER)
    assert await page.evaluate("() => window.__picks") == ["w1:Triangle"]

    result = await _apply(page, record_out, TEXT_OPENER)

    read = result["read_locator"]
    assert record_out["read_source"] == "node"
    assert read.startswith("xpath=") and "Polygon" not in read
    assert await _read(page, read) == "Triangle"
    assert await page.locator(read).evaluate(
        "e => e.parentElement === document.querySelectorAll('.w')[1]"
    )


async def test_an_already_shown_value_never_ships_a_locator_that_holds_it(page):
    """dd03's shape, the second widget already showing the picked "Polygon": its text locator read "Polygon"
    alone before the click and still does, but on a wrong pick nth=1 slides to the third widget (bs #31)."""
    record_out: dict = {}
    await _pick(page, "textonly3", "Polygon", record_out, locator=TEXT_OPENER)
    assert await page.evaluate("() => window.__picks") == ["w1:Polygon"]

    result = await _apply(page, record_out, TEXT_OPENER)

    read = result["read_locator"]
    assert record_out["read_source"] == "node"
    assert read.startswith("xpath=") and "Polygon" not in read
    assert await page.locator(read).evaluate(
        "e => e.parentElement === document.querySelectorAll('.w')[1]"
    )


async def test_blind_input_moves_to_the_parent_that_shows_the_value(page):
    """react-select's shape: the opener is an input the pick empties; the value shows beside it."""
    record_out: dict = {}
    await _pick(page, "blindinput", "Germany", record_out)

    result = await _apply(page, record_out)

    assert await page.locator(OPENER).input_value() == ""
    assert record_out["read_source"] == "parent"
    assert await _read(page, result["read_locator"]) == "Germany"


async def test_kept_list_container_is_refused_for_its_value_element(page):
    """Chosen's shape: the opener keeps the option list (off-screen, still rendered) after the first open."""
    record_out: dict = {}
    await _pick(page, "keptlist", "Germany", record_out)
    assert shows(await _read(page, OPENER), "India")  # the old proof's pick reads the whole list

    result = await _apply(page, record_out)

    read = result["read_locator"]
    assert record_out["read_source"] == "inner"
    assert await _read(page, read) == "Germany"
    assert not shows(await page.locator(read).evaluate(ALL_TEXT_JS), "India")


async def test_fading_menu_container_is_refused_structurally(page):
    """Fomantic's shape: the menu stays visible for 400 ms after the pick. Proved once it is gone, the
    container reads only "Germany", yet every option is still under it: it is refused, so a replay's read
    taken right after the pick shows no other option."""
    record_out: dict = {}
    await _pick(page, "fadinglist", "Germany", record_out)
    await page.wait_for_timeout(600)
    assert await _read(page, OPENER) == "Germany"

    result = await _apply(page, record_out)

    read = result["read_locator"]
    assert record_out["read_source"] == "inner"
    await _open(page, "fadinglist")
    await page.locator(OPENER).click()
    await page.locator("#ship [role=option]", has_text="Germany").click()
    now = await _read(page, read)
    assert shows(now, "Germany") and not shows_other(now, "Germany", BASE)


async def test_roleless_fading_menu_container_is_refused(page):
    """Fomantic UI 2.9.3's shape: no role anywhere in the menu, which stays visible for 400 ms after the pick.
    The option texts come from the picked item's peers, so the container is refused, and a replay's read
    taken right after the pick shows no other option."""
    record_out: dict = {}
    await _pick(page, "rolelessfade", "Germany", record_out)

    result = await _apply(page, record_out)

    read = result["read_locator"]
    assert read and read != OPENER and record_out["read_source"] == "inner"
    await _open(page, "rolelessfade")
    await page.locator(OPENER).click()
    await page.locator("#ship .item", has_text="Germany").click()
    now = await _read(page, read)
    all_text = await page.locator(read).evaluate(ALL_TEXT_JS)
    assert shows(now, "Germany") and not shows_other(now, "Germany", BASE)
    assert not shows_other(all_text, "Germany", BASE)


async def test_value_display_inside_a_listbox_role_is_reached(page):
    """Choices.js' shape: the value sits inside a role=listbox element; the opener holds the option menu."""
    record_out: dict = {}
    await _pick(page, "listboxvalue", "Germany", record_out)

    result = await _apply(page, record_out)

    assert record_out["read_source"] == "inner"
    assert await _read(page, result["read_locator"]) == "Germany"


async def test_already_chosen_value_keeps_a_read(page):
    """Choosing the value the field already shows changes nothing on screen: no reason to refuse."""
    record_out: dict = {}
    await _pick(page, "presetvalue", "Germany", record_out)
    assert record_out["shown_before"] == "Germany"

    result = await _apply(page, record_out)

    assert result["read_locator"] == OPENER


async def test_blind_input_already_showing_the_value_keeps_a_read(page):
    """react-select with "Germany" already chosen: the input reads "" before and after, so the opener showed
    nothing; the parent showed "Germany" and no other option before the click, and still shows it."""
    record_out: dict = {}
    await _pick(page, "blindpreset", "Germany", record_out)
    assert record_out["shown_before"] == ""

    result = await _apply(page, record_out)

    assert record_out["read_source"] == "parent"
    assert await _read(page, result["read_locator"]) == "Germany"


async def test_list_kept_before_the_value_is_never_the_read(page):
    """Nice Select's shape: the opener holds its list (out of sight, still rendered) BEFORE its value element,
    so the opener's text showed every option before the click. The list's own "Canada" item reads "Canada"
    before and after; only the value element changed with the pick."""
    record_out: dict = {}
    await _pick(page, "listfirst", "Canada", record_out)
    assert await page.evaluate("() => window.__picks") == ["ship:Canada"]

    result = await _apply(page, record_out)

    read = result["read_locator"]
    assert record_out["read_source"] == "inner"
    assert await page.locator(read).evaluate("e => e.matches('#ship > .text')")
    assert await _read(page, read) == "Canada"


async def test_the_picked_options_own_item_is_never_the_read(page):
    """The value element shows a code instead: the picked option's own item is then the only element that
    showed "Canada" and no other option before the click, and it is still refused."""
    record_out: dict = {}
    await _pick(page, "listfirst", "Canada", record_out)
    await page.locator("#ship > .text").evaluate("e => { e.textContent = 'CA'; }")

    result = await _apply(page, record_out)

    assert result["read_locator"] == ""


async def test_a_wrapper_around_the_picked_option_is_never_the_read(page):
    """Each kept option sits in its own div.wrap: the wrapper of "Canada" read "Canada" alone before the click
    and still does, on ANY pick of it; it holds the picked option, so it is refused like the option itself."""
    record_out: dict = {}
    await _pick(page, "listfirst-wrap", "Canada", record_out)
    assert await page.evaluate("() => window.__picks") == ["ship:Canada"]

    result = await _apply(page, record_out)

    read = result["read_locator"]
    assert await page.locator(read).evaluate("e => e.matches('#ship > .text')")
    assert await _read(page, read) == "Canada"


async def test_dark_red_is_not_refused_for_containing_red(page):
    record_out: dict = {}
    await _pick(page, "darkred", "Dark Red", record_out)

    result = await _apply(page, record_out)

    assert result["read_locator"] == OPENER


@pytest.mark.parametrize("shape, shown", [("near", "Germany (DE)"), ("case", "GERMANY")])
async def test_near_and_case_matches_are_shown(page, shape, shown):
    record_out: dict = {}
    await _pick(page, shape, "Germany", record_out)

    result = await _apply(page, record_out)

    assert result["read_locator"] == OPENER
    assert await _read(page, OPENER) == shown


async def test_replaced_opener_accepts_only_the_safe_list_that_shows_the_value(page):
    """The new node shows the old text again: the name and the id count 1 but show no choice. The field
    around it now shows the value and no other option, but a replaced opener gets no position candidate."""
    record_out: dict = {}
    await _pick(page, "replace", "Germany", record_out, listed=["div.box"])
    await page.evaluate(
        """() => { const s = document.getElementById('ship'); s.textContent = 'Choose';
        document.getElementById('ship-list').remove();
        s.parentNode.appendChild(Object.assign(document.createElement('span'), {textContent: 'Germany'})); }"""
    )

    result = await _apply(page, record_out, "div.box")

    assert result["read_locator"] == "" and record_out["read_refused"] is True


async def test_an_inner_element_replaced_by_the_pick_is_not_accepted(page):
    """The value display is a new node after the pick: it has no read from before the click."""
    record_out: dict = {}
    await _pick(page, "listboxvalue", "Germany", record_out)
    await page.evaluate(
        "() => { const i = document.querySelector('#ship .choices__inner'); i.replaceWith(i.cloneNode(true)); }"
    )

    result = await _apply(page, record_out)

    assert result["read_locator"] == "" and "read_source" not in record_out


async def _simulated_pick(page, shape: str) -> dict:
    """The tier's document scans do not reach into a shadow root, so no pick is recorded there: the reads
    before the click are taken as the tier takes them, then the opener shows the value."""
    await _open(page, shape)
    opener = page.locator(OPENER)
    await _reads_before(page, opener, [])
    await opener.evaluate("e => { e.textContent = 'Germany'; }")
    record_out = {
        "outcome": "recorded",
        "option_locator": 'role=option[name="Germany"]',
        "shown_before": "Choose",
        "value": "Germany",
        "picked_text": "Germany",
        "option_texts": BASE,
        "before_listed": {},
    }
    result = await _apply(page, record_out)
    return {"read": result["read_locator"], "source": record_out.get("read_source")}


async def test_shadow_opener_gets_no_position_candidates(page):
    control = await _simulated_pick(page, "exact")
    assert control["source"] == "node" and control["read"].startswith("xpath=")

    assert await _simulated_pick(page, "shadow") == {"read": "", "source": None}


async def test_frame_read_is_prefixed_and_its_stability_is_classified_inside(page):
    await page.goto(
        (FIXTURES_DIR / "record_tier_dropdowns_frame.html").resolve().as_uri()
        + "?shape=blindinput",
        wait_until="load",
    )
    root = page.frame_locator(FRAME)
    await root.locator(OPENER).wait_for(state="attached")
    record_out: dict = {}
    await _tier(
        page, f"{FRAME} >>> #ship", "Germany", record_out, listed=[OPENER], iframe_context=FRAME
    )
    result = _result(f"{FRAME} >>> #ship", [f"{FRAME} >>> #ship"])

    await apply_record_result(result, record_out, root, root.locator(OPENER), FRAME)

    read = result["read_locator"]
    assert read.startswith(f"{FRAME} >>> xpath=") and record_out["read_source"] == "parent"
    assert await _read(root, strip_frame(read, FRAME)) == "Germany"
    assert result["read_stability"] == "positional"


@pytest.mark.parametrize(
    "frame, stability",
    [
        pytest.param(FRAME, "stable", id="named-frame"),
        pytest.param("iframe >> nth=1", "positional", id="ordinal-frame"),
    ],
)
async def test_read_stability_follows_the_frame_hop(frame, stability):
    """bs's framed-result rule (apply_frame_to_result): an ordinal frame hop makes even a stable read id
    positional; a named frame's read is judged inside it."""
    read = f'{frame} >>> [id="ship"]'
    record_out = {"outcome": "recorded", "option_locator": f'{frame} >>> [id="opt-de"]'}
    result = _result(f"{frame} >>> #ship", [])
    with patch("browser_service.agent.record_tier._read_locator", new=AsyncMock(return_value=read)):
        await apply_record_result(result, record_out, MagicMock(), MagicMock(), frame)

    assert result["read_locator"] == read
    assert result["read_stability"] == stability


@pytest.mark.parametrize(
    "listed, read, source",
    [
        pytest.param([OPENER], OPENER, "listed", id="listed"),
        pytest.param([], 'role=combobox[name="Shipping country"]', "own", id="own"),
    ],
)
async def test_read_source_is_set(page, listed, read, source):
    record_out: dict = {}
    await _pick(page, "exact", "Germany", record_out, listed=listed)

    result = await _apply(page, record_out)

    assert result["read_locator"] == read and record_out["read_source"] == source
    assert result["read_stability"] == "stable"


@pytest.mark.parametrize("error", [None, RuntimeError("Germany India")], ids=["ok", "raises"])
async def test_the_read_proof_logs_no_value_read_or_option_text(page, caplog, error):
    names = ("browser_service.agent.record_tier", "browser_service.locators.smart_locator")
    record_out: dict = {}
    await _pick(page, "keptlist", "Germany", record_out)
    shorten = (
        patch("browser_service.agent.record_tier._shorten_xpath", new=AsyncMock(side_effect=error))
        if error
        else nullcontext()
    )
    with (
        caplog.at_level("DEBUG", logger=names[0]),
        caplog.at_level("DEBUG", logger=names[1]),
        shorten,
    ):
        await _apply(page, record_out)

    logged = " ".join(r.getMessage() for r in caplog.records if r.name in names)
    assert ("RuntimeError" if error else "Shortened xpath") in logged  # the proof did log
    for text in ("Germany", "India", "Canada", "Brazil", "Choose"):
        assert text not in logged


# --- the visible widget of a hidden <select> (fixture shapes hidden*, visibleselect; #ship is the select) ---

WIDGET = "#ship_chosen"


async def _choose_in_widget(page, widget: str, option: str) -> None:
    await page.locator(widget).click()
    await page.locator(widget).locator("li", has_text=option).click()


@pytest.mark.parametrize(
    "shape, widget, visible, writes_back",
    [
        pytest.param("hiddennext", WIDGET, False, True, id="next"),
        pytest.param("hiddengrand", "div[role=combobox] >> nth=1", False, True, id="grand"),
        pytest.param("hiddenwrong", WIDGET, False, False, id="wrong"),
        pytest.param("visibleselect", WIDGET, True, True, id="visible"),
    ],
)
async def test_hidden_select_shapes(page, shape, widget, visible, writes_back):
    """What Task 4's route tests rely on: the select is hidden to Playwright (except the 1-px clip), and the widget
    opens a list whose pick writes the choice into the select (except ``hiddenwrong``)."""
    await _open(page, shape)
    assert await page.locator(OPENER).is_visible() is visible
    await _choose_in_widget(page, widget, "Germany")
    assert await page.locator(OPENER).input_value() == ("Germany" if writes_back else "")
    assert await page.evaluate("() => window.__picks") == ["ship:Germany"]


async def test_widget_is_the_next_sibling_with_the_selects_id(page):
    await _open(page, "hiddennext")

    pick = await hidden_select_widget(page, page.locator(OPENER))

    assert pick.kind == "next" and pick.locator == "id=ship_chosen"
    assert pick.element_info["tagName"] == "div" and pick.element_info["id"] == "ship_chosen"
    assert pick.element_info["className"] == "box"


async def test_widget_is_the_grandparent_combobox(page):
    """The parent (div.inner) shows no signal, so the grandparent (role=combobox) is next; it has no id of its
    own, so its locator is anchored on the select's stable id."""
    await _open(page, "hiddengrand")

    pick = await hidden_select_widget(page, page.locator(OPENER))

    assert pick.kind == "grandparent"
    assert pick.locator == "xpath=//select[@id='ship']/../.."
    assert await page.locator(pick.locator).get_attribute("role") == "combobox"
    assert pick.element_info["id"] == "" and pick.element_info["tagName"] == "div"


@pytest.mark.parametrize(
    "drop, anchored",
    [
        pytest.param("id", "xpath=//select[@name='ship']/../..", id="name"),
        pytest.param("id name", None, id="position"),
    ],
)
async def test_widget_locator_falls_back_to_the_name_then_the_position(page, drop, anchored):
    await _open(page, "hiddengrand")
    sel = page.locator("select").nth(1)  # #ship, the second field
    for attr in drop.split():
        await sel.evaluate("(e, a) => e.removeAttribute(a)", attr)

    pick = await hidden_select_widget(page, sel)

    if anchored:
        assert pick.locator == anchored
    else:
        assert pick.locator.startswith("xpath=//") and "@" not in pick.locator
        assert classify_locator(pick.locator) == "positional"
    assert await page.locator(pick.locator).count() == 1
    assert await page.locator(pick.locator).evaluate(
        "(e, s) => e === s.parentElement.parentElement", await sel.element_handle()
    )


async def test_no_widget_without_a_signal(page):
    await _open(page, "hiddennowidget")

    assert await hidden_select_widget(page, page.locator(OPENER)) is None


async def test_label_and_holders_of_another_select_are_never_widgets(page):
    """A LABEL showing every signal is never the widget; the same element as a div is (the control). A neighbour
    that holds another <select> is never the widget either."""
    await _open(page, "hiddennowidget")
    sel = page.locator(OPENER)
    await page.evaluate(
        """() => { const s = document.getElementById('ship'), lb = document.createElement('label');
        for (const [a, v] of [['for', 'ship'], ['role', 'combobox'], ['class', 'dropdown']]) lb.setAttribute(a, v);
        lb.textContent = 'Shipping country'; s.replaceWith(lb); lb.appendChild(s); }"""
    )
    assert await hidden_select_widget(page, sel) is None

    await page.evaluate(
        """() => { const lb = document.querySelector('label[for=ship]'), d = document.createElement('div');
        for (const a of lb.attributes) d.setAttribute(a.name, a.value);
        d.append(...lb.childNodes); lb.replaceWith(d); }"""
    )
    assert (await hidden_select_widget(page, sel)).kind == "parent"

    await _open(page, "hiddennext")
    assert (await hidden_select_widget(page, sel)).kind == "next"
    await page.locator(WIDGET).evaluate("e => e.appendChild(document.createElement('select'))")
    assert await hidden_select_widget(page, sel) is None


async def test_select_text_reads_the_chosen_option(page):
    await _open(page, "hiddennext")
    assert await select_text(page.locator(OPENER)) == ""  # "Choose", whose value is empty

    await _choose_in_widget(page, WIDGET, "Germany")

    assert await select_text(page.locator(OPENER)) == "Germany"


def _select_result() -> dict:
    """The dropdown handler's result for the hidden select."""
    return {
        **_result("id=ship", ["id=ship", '[id="ship"]']),
        "element_type": "dropdown",
        "dropdown_framework": "native",
        "select_id": "ship",
        "element_info": {"tagName": "select", "id": "ship", "className": ""},
    }


async def test_apply_record_result_rewrites_the_result_to_the_widget(page):
    record_out: dict = {}
    await _pick(page, "hiddennext", "Germany", record_out, locator=WIDGET)
    assert record_out["outcome"] == "recorded"
    pick = await hidden_select_widget(page, page.locator(OPENER))
    stability = classify_locator(pick.locator)
    record_out["widget"] = {
        "locator": pick.locator,
        "element_info": pick.element_info,
        "stability": stability,
    }
    result = _select_result()

    await apply_record_result(result, record_out, page, page.locator(WIDGET))

    assert result["best_locator"] == "id=ship_chosen" and result["stability"] == "stable"
    [entry] = result["all_locators"]
    assert entry["locator"] == "id=ship_chosen" and entry["type"] == "record-widget"
    assert entry["unique"] is True and entry["valid"] is True and entry["count"] == 1
    assert entry["stability"] == stability and entry["strategy"]
    assert entry["quality_score"] == 100
    assert result["element_info"] == pick.element_info
    assert result["element_info"]["id"] == "ship_chosen"
    for key in ("element_type", "dropdown_framework", "select_id"):
        assert key not in result
    assert result["option_locator"] == record_out["option_locator"] and result["read_locator"]


@pytest.mark.parametrize("on_result", [False, True], ids=["argument", "result"])
async def test_apply_record_result_frames_the_widget_locator(on_result):
    """The widget's locator is in-frame; the result gets it frame-prefixed, from the argument or the result's own
    ``iframe_context``. Without a widget the result keeps the select."""
    opener = MagicMock()
    opener.element_handle = AsyncMock(side_effect=RuntimeError)  # no read locator: no page needed
    widget = {
        "locator": "id=ship_chosen",
        "element_info": {"tagName": "div"},
        "stability": "stable",
    }
    result = _select_result()
    if on_result:
        result["iframe_context"] = FRAME
    record_out = {"outcome": "recorded", "option_locator": "o", "widget": widget}

    await apply_record_result(result, record_out, None, opener, None if on_result else FRAME)

    assert result["best_locator"] == result["all_locators"][0]["locator"]
    assert result["best_locator"] == f"{FRAME} >>> id=ship_chosen"

    result = _select_result()
    await apply_record_result(result, {"outcome": "recorded", "option_locator": "o"}, None, opener)
    assert result["best_locator"] == "id=ship" and result["select_id"] == "ship"

"""
The record tier's call site in ``register_custom_actions`` (agent/registration.py) hands the step's
frame to ``apply_record_result``: a result that carries the frame only inside its locator strings
(no ``iframe_context`` key) still gets a read locator with the frame prefix. It also hands the
result's locator strings to the tier as its listed read candidates.

``_record_tier_step`` chooses a native select Playwright counts hidden through its visible widget
(proven by the select's own chosen text, else Escape and today's path, never a refusal), and every
select step the tier does not run on logs one fixed ``record_tier=skipped`` line, never a value.
"""

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from playwright.async_api import async_playwright

from browser_service.agent import registration
from browser_service.agent.record_tier import (
    RecordResult,
    WidgetPick,
    apply_record_result,
    other_option,
    record_choice,
    select_text,
)
from browser_service.agent.registration import (
    _do_interaction,
    _record_tier_step,
    register_custom_actions,
)

pytestmark = pytest.mark.integration

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "test_locators"
    / "locator_fixtures"
    / "record_tier_dropdowns_frame.html"
)
FRAME = 'iframe[id="app-frame"]'
OPENER_LOCATOR = f'{FRAME} >>> #ship:has-text("Choose")'


class FakeNode:
    node_name = "DIV"
    attributes: dict = {}
    xpath = "/html/body/div"
    parent_node = None
    absolute_position = SimpleNamespace(x=100, y=100, width=50, height=20)

    def get_all_children_text(self):
        return "Choose"


class FakeBrowserSession:
    cdp_url = "ws://127.0.0.1:9222/devtools/browser/00000000-0000-0000-0000-000000000000"
    cdp_client = None
    is_cdp_connected = True
    _original_viewport_size = (1920, 1080)
    agent_focus_target_id = None
    logger = logging.getLogger(
        __name__
    )  # browser-use's timing wrapper reads it on a call over 0.25 s

    async def get_selector_map(self):
        return {1: FakeNode()}

    async def get_current_page_url(self):
        return "https://example.test/"


class FakeAgent:
    tools = None


def _playwright_returning(page):
    ctx = MagicMock()
    ctx.pages = [page]
    browser = MagicMock()
    browser.contexts = [ctx]
    instance = MagicMock()
    instance.chromium.connect_over_cdp = AsyncMock(return_value=browser)
    starter = MagicMock()
    starter.start = AsyncMock(return_value=instance)
    return MagicMock(return_value=starter)


async def test_the_call_site_hands_the_step_frame_to_the_read_locator():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        try:
            page = await (await browser.new_context()).new_page()
            await page.goto(FIXTURE.resolve().as_uri() + "?shape=exact", wait_until="load")
            await page.frame_locator(FRAME).locator("#ship").wait_for(state="attached")

            async def recorded(*_args, record_out, **_kw):
                # a pick as the tier records it: the opener's handle and reads from before, then the value shown
                ship = page.frame_locator(FRAME).locator("#ship")
                record_out["opener_handle"] = await ship.element_handle()
                await ship.evaluate("e => { e.textContent = 'Germany'; }")
                record_out.update(
                    outcome="recorded",
                    option_locator='role=option[name="Germany"]',
                    option_typed=False,
                    field_name="Shipping country",
                    shown_before="Choose",
                    value="Germany",
                    picked_text="Germany",
                    option_texts=["India", "Canada", "Germany", "Brazil"],
                    before_listed={
                        '#ship:has-text("Choose")': "Choose",
                        'role=combobox[name="Shipping country"]': "Choose",
                        '[id="ship"]': "Choose",
                    },
                )
                return "picked", "success", "select", "Germany"

            found = {  # the frame is in the locator strings only: no ``iframe_context`` key
                "found": True,
                "best_locator": OPENER_LOCATOR,
                "all_locators": [{"locator": OPENER_LOCATOR}],
                "validated": True,
                "count": 1,
                "unique": True,
                "valid": True,
                "validation_method": "playwright",
            }
            agent = FakeAgent()
            elements = [{"id": "elem_1", "action": "select", "value": "Germany"}]
            with (
                patch(
                    "browser_service.agent.actions.find_unique_locator_action",
                    new=AsyncMock(return_value=found),
                ),
                patch("playwright.async_api.async_playwright", new=_playwright_returning(page)),
                patch("browser_service.agent.registration._do_interaction", new=recorded),
                patch(
                    "browser_service.agent.registration._detect_iframe_context",
                    return_value=(FRAME, None),
                ),
            ):
                assert register_custom_actions(agent, elements=elements) is True
                out = await agent.tools.registry.execute_action(
                    "find_unique_locator",
                    {
                        "element_id": "elem_1",
                        "element_description": "the shipping country",
                        "x": 500,
                        "y": 300,
                    },
                    browser_session=FakeBrowserSession(),
                )
        finally:
            await browser.close()

    assert out.metadata["read_locator"] == f'{FRAME} >>> role=combobox[name="Shipping country"]'


# --- Task 4: the hidden-select route, a log line for every skip, the call site's read candidates ---

REGISTRATION = "browser_service.agent.registration"
FIXTURES_DIR = FIXTURE.parent
BASE = ["India", "Canada", "Germany", "Brazil"]
SELECT = "#ship"  # in the hidden* / visibleselect shapes #ship is the native <select>


@pytest.fixture
async def page():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        ctx = await browser.new_context(viewport={"width": 1280, "height": 900})
        try:
            yield await ctx.new_page()
        finally:
            await browser.close()


async def _open(page, shape: str, name: str = "record_tier_dropdowns.html") -> None:
    await page.goto((FIXTURES_DIR / name).resolve().as_uri() + f"?shape={shape}", wait_until="load")


def _tier_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "record_tier=" in r.getMessage()]


async def _step(page, locator: str, value: str, record_out: dict, performed: set | None = None):
    return await _record_tier_step(
        page, locator, None, value, "elem_1", set() if performed is None else performed, record_out
    )


@pytest.mark.parametrize(
    "name, shape, locator",
    [
        pytest.param("record_tier_dropdowns.html", "visibleselect", SELECT, id="one-px-clip"),
        pytest.param("interaction_frame_inner.html", "", "id=plan", id="plain"),
    ],
)
async def test_visible_select_is_skipped_with_native_select(page, caplog, name, shape, locator):
    await _open(page, shape, name)
    record_out: dict = {}

    with caplog.at_level("INFO", logger=REGISTRATION):
        assert await _step(page, locator, "Germany", record_out) == (None, None)

    assert _tier_lines(caplog) == ["   record_tier=skipped reason=native_select element=elem_1"]
    assert record_out == {}


async def test_hidden_select_is_recorded_through_its_widget(page, caplog):
    """Chosen's shape: the select is display:none, its next sibling div#ship_chosen is the widget. The pick goes
    through the widget, the select's own chosen text proves it, and the result is rewritten to the widget, whose
    handle is the node the read proof lands on."""
    await _open(page, "hiddennext")
    record_out: dict = {"read_listed": [SELECT]}
    performed: set = set()

    with caplog.at_level("INFO", logger=REGISTRATION):
        note, status, _, _ = await _do_interaction(
            None,
            page,
            SELECT,
            "elem_1",
            None,
            {"elem_1": {"action": "select", "value": "Germany"}},
            performed,
            record_out=record_out,
        )

    assert (status, performed) == ("auto_ok", {"elem_1"}), note
    assert await select_text(page.locator(SELECT)) == "Germany"
    assert await page.evaluate("() => window.__picks") == ["ship:Germany"]
    assert record_out["widget"]["locator"] == "id=ship_chosen"
    assert record_out["widget"]["stability"] == "stable"
    assert record_out["widget"]["element_info"]["id"] == "ship_chosen"
    assert record_out["value"] == "Germany" and record_out["picked_text"] == "Germany"
    assert record_out["option_texts"] == BASE
    assert list(record_out["before_listed"])[0] == "id=ship_chosen"  # the widget, not the select
    assert _tier_lines(caplog) == ["   record_tier=recorded element=elem_1"]

    result = {
        "element_id": "elem_1",
        "found": True,
        "best_locator": "id=ship",
        "all_locators": [{"locator": "id=ship"}],
        "element_info": {"tagName": "select", "id": "ship"},
        "select_id": "ship",
    }
    await apply_record_result(result, record_out, page, page.locator(SELECT))

    assert result["best_locator"] == "id=ship_chosen" and "select_id" not in result
    read = result["read_locator"]
    assert read and await page.locator(read).inner_text() == "Germany"
    assert await page.locator(read).evaluate("e => !!e.closest('#ship_chosen')")


async def test_hidden_select_with_no_widget_takes_todays_path(page, caplog):
    await _open(page, "hiddennowidget")
    record_out: dict = {}

    with caplog.at_level("INFO", logger=REGISTRATION):
        assert await _step(page, SELECT, "Germany", record_out) == (None, None)

    assert _tier_lines(caplog) == [
        "   record_tier=skipped reason=hidden_select_no_widget element=elem_1"
    ]
    assert record_out == {}


@pytest.mark.parametrize(
    "shape, value, picks, escapes",
    [
        # the widget shows the pick, the select keeps "Choose": a neighbour that does not drive this select
        pytest.param("hiddenwrong", "Germany", ["ship:Germany"], 1, id="select-unchanged"),
        # the widget's list proves the option absent: never reported for a hidden select; the tier
        # already pressed Escape, a second one would reach whatever holds focus
        pytest.param("hiddennext", "Atlantis", [], 0, id="option-missing"),
    ],
)
async def test_unproven_widget_pick_presses_escape_and_never_refuses(
    page, caplog, shape, value, picks, escapes
):
    await _open(page, shape)
    record_out: dict = {}
    performed: set = set()

    with (
        patch(f"{REGISTRATION}._escape", wraps=registration._escape) as escape,
        caplog.at_level("INFO", logger=REGISTRATION),
    ):
        assert await _step(page, SELECT, value, record_out, performed) == (None, None)

    assert escape.await_count == escapes
    assert _tier_lines(caplog) == [
        "   record_tier=skipped reason=hidden_select_not_proven element=elem_1"
    ]
    assert record_out == {} and performed == set()  # no outcome, no refusal: today's path decides
    assert await page.evaluate("() => window.__picks") == picks


async def test_preset_hidden_select_switches_away_and_back_through_its_widget(page, caplog):
    """The select already shows the value, so a pick of it proves nothing: the tier first picks another option
    through the widget and needs the select to show it, then picks the value as before. The read proof is the
    second pick's: the widget read "India" before it."""
    await _open(page, "hiddenpreset")
    assert await select_text(page.locator(SELECT)) == "Germany"
    record_out: dict = {"read_listed": [SELECT]}
    performed: set = set()

    with caplog.at_level("INFO", logger=REGISTRATION):
        done, _ = await _step(page, SELECT, "Germany", record_out, performed)

    assert done is not None and done[1] == "auto_ok" and performed == {"elem_1"}, done
    assert await page.evaluate("() => window.__picks") == ["ship:India", "ship:Germany"]
    assert await select_text(page.locator(SELECT)) == "Germany"
    assert record_out["widget"]["locator"] == "id=ship_chosen"
    assert record_out["before_listed"]["id=ship_chosen"] == "India"
    assert _tier_lines(caplog) == ["   record_tier=recorded element=elem_1"]

    result = {
        "element_id": "elem_1",
        "found": True,
        "best_locator": "id=ship",
        "all_locators": [{"locator": "id=ship"}],
        "element_info": {"tagName": "select", "id": "ship"},
        "select_id": "ship",
    }
    await apply_record_result(result, record_out, page, page.locator(SELECT))

    read = result["read_locator"]
    assert read and await page.locator(read).inner_text() == "Germany"


@pytest.mark.parametrize(
    "shape, picks",
    [
        # the other field's list has no India: the switch records nothing
        pytest.param("hiddenpresetother", [], id="no-india"),
        # it has every option: the switch records India in the WRONG field and only the select's text refuses it;
        # that pick is not undone (a stated limit)
        pytest.param("hiddenpresetotherfull", ["size:India"], id="every-option"),
    ],
)
async def test_preset_select_whose_wrapper_opens_another_fields_list_is_not_proven(
    page, caplog, shape, picks
):
    """CodeRabbit's page: the select's parent div.dropdown opens another field's list, which holds the value too.
    The switch to India never makes the select show India: not proven, today's path, no pick of the value."""
    await _open(page, shape)
    record_out: dict = {}
    performed: set = set()

    with caplog.at_level("INFO", logger=REGISTRATION):
        assert await _step(page, SELECT, "Germany", record_out, performed) == (None, None)

    assert _tier_lines(caplog) == [
        "   record_tier=skipped reason=hidden_select_not_proven element=elem_1"
    ]
    assert record_out == {} and performed == set()
    assert await select_text(page.locator(SELECT)) == "Germany"
    assert await page.evaluate("() => window.__picks") == picks


async def test_switch_that_lands_on_an_option_showing_the_value_is_not_proven():
    """The select shows "Dark Red"; the switch to "Red" is recorded but the select then reads "Dark Red", which shows
    both: only the "and not the value" half refuses it, and the value is never picked."""
    select = MagicMock()
    select.evaluate = AsyncMock(return_value="SELECT")
    select.is_visible = AsyncMock(return_value=False)
    select.element_handle = AsyncMock(return_value=None)
    page = MagicMock()
    page.locator.return_value = select
    choice = AsyncMock(return_value=RecordResult("recorded"))
    with (
        patch(
            f"{REGISTRATION}.hidden_select_widget",
            AsyncMock(return_value=WidgetPick("id=w", "next", {})),
        ),
        patch(f"{REGISTRATION}.other_option", AsyncMock(return_value="Red")),
        patch(f"{REGISTRATION}.record_choice", choice),
        patch(f"{REGISTRATION}.select_text", AsyncMock(return_value="Dark Red")),
        patch(f"{REGISTRATION}._escape", AsyncMock()),
    ):
        assert await _step(page, "#ship", "Dark Red", {}) == (None, None)

    choice.assert_awaited_once()  # the switch only
    assert choice.await_args.args[3] == "Red"


async def test_preset_select_with_no_other_option_is_never_clicked(page, caplog):
    await _open(page, "hiddenpresetonly")
    record_out: dict = {}

    with (
        patch(f"{REGISTRATION}.record_choice", wraps=registration.record_choice) as choice,
        caplog.at_level("INFO", logger=REGISTRATION),
    ):
        assert await _step(page, SELECT, "Germany", record_out) == (None, None)

    choice.assert_not_awaited()
    assert await page.evaluate("() => window.__picks") == []
    assert _tier_lines(caplog) == [
        "   record_tier=skipped reason=hidden_select_no_other element=elem_1"
    ]
    assert record_out == {}


@pytest.mark.parametrize(
    "options, value, other",
    [
        pytest.param(
            '<option value="">Choose</option><option selected>Germany</option><option>India</option>',
            "Germany",
            "India",
            id="placeholder-skipped",
        ),
        pytest.param(
            '<option disabled>India</option><optgroup label="G" disabled><option>Canada</option></optgroup>'
            "<option selected>Germany</option><option>Brazil</option>",
            "Germany",
            "Brazil",
            id="disabled-skipped",
        ),
        pytest.param(
            "<option>Dark Red</option><option selected>Red</option><option>Blue</option>",
            "Red",
            "Blue",
            id="dark-red-shows-red",
        ),
        pytest.param(
            '<option value="x"> </option><option selected>Germany</option><option>India</option>',
            "Germany",
            "India",
            id="blank-text-skipped",
        ),
        pytest.param(
            '<option value="">Choose</option><option selected>Germany</option>',
            "Germany",
            "",
            id="none",
        ),
    ],
)
async def test_other_option(page, options, value, other):
    await page.set_content(f'<select id="s">{options}</select>')

    assert await other_option(page.locator("#s"), value) == other


async def test_other_option_on_a_multiple_select_is_empty(page):
    """A pick on a multi-select ADDS to the selection: switching away would leave a stray option selected."""
    await page.set_content(
        '<select id="s" multiple><option selected>Germany</option><option>India</option></select>'
    )

    assert await other_option(page.locator("#s"), "Germany") == ""


async def test_other_option_unreadable_is_empty_and_logs_the_type_only(caplog):
    select = MagicMock()
    select.evaluate = AsyncMock(side_effect=RuntimeError("Germany"))

    with caplog.at_level("DEBUG", logger="browser_service.agent.record_tier"):
        assert await other_option(select, "Germany") == ""

    assert "RuntimeError" in caplog.text and "Germany" not in caplog.text


@pytest.mark.parametrize(
    "value, kwargs, reason",
    [
        pytest.param("", {}, "no_value", id="empty"),
        pytest.param("{{PIN}}", {"secrets": {"PIN": "Germany"}}, "secret", id="secret"),
        pytest.param(
            "Germany", {"dropdown_framework": "tom-select"}, "tom_select", id="tom-select"
        ),
    ],
)
async def test_skip_lines_at_the_call_site(page, caplog, value, kwargs, reason):
    await _open(page, "exact")
    today = AsyncMock(return_value=("", "not_applicable"))

    with (
        patch(f"{REGISTRATION}._do_interaction_playwright", today),
        caplog.at_level("INFO", logger=REGISTRATION),
    ):
        await _do_interaction(
            None,
            page,
            "#ship",
            "elem_1",
            None,
            {"elem_1": {"action": "select", "value": value}},
            set(),
            record_out={},
            **kwargs,
        )

    today.assert_awaited_once()  # today's path ran
    assert _tier_lines(caplog) == [f"   record_tier=skipped reason={reason} element=elem_1"]
    assert await page.evaluate("() => window.__picks") == []


async def test_call_site_hands_listed_candidates_and_value_to_the_tier(caplog):
    """The result's locator strings, frame-stripped, best first, once each, are the tier's listed read
    candidates; what the tier captured and its value reach the read proof."""
    seen: dict = {}

    async def tier(*args, **kwargs):
        seen["read_listed"] = kwargs.get("read_listed")
        return await record_choice(*args, **kwargs)

    async def apply(result, record_out, *args):
        seen["record_out"] = dict(record_out)
        return await apply_record_result(result, record_out, *args)

    best = f'{FRAME} >>> #ship:has-text("Choose")'
    found = {
        "found": True,
        "best_locator": best,
        "all_locators": [{"locator": best}, {"locator": f"{FRAME} >>> #ship"}, {"locator": best}],
        "validated": True,
        "count": 1,
        "unique": True,
        "valid": True,
        "validation_method": "playwright",
    }
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        try:
            page = await (await browser.new_context()).new_page()
            await page.goto(FIXTURE.resolve().as_uri() + "?shape=exact", wait_until="load")
            await page.frame_locator(FRAME).locator("#ship").wait_for(state="attached")
            agent = FakeAgent()
            elements = [{"id": "elem_1", "action": "select", "value": "Germany"}]
            with (
                patch(
                    "browser_service.agent.actions.find_unique_locator_action",
                    new=AsyncMock(return_value=found),
                ),
                patch("playwright.async_api.async_playwright", new=_playwright_returning(page)),
                patch(f"{REGISTRATION}.record_choice", new=tier),
                patch(f"{REGISTRATION}.apply_record_result", new=apply),
                patch(f"{REGISTRATION}._detect_iframe_context", return_value=(FRAME, None)),
                caplog.at_level("INFO", logger=REGISTRATION),
            ):
                assert register_custom_actions(agent, elements=elements) is True
                out = await agent.tools.registry.execute_action(
                    "find_unique_locator",
                    {
                        "element_id": "elem_1",
                        "element_description": "the shipping country",
                        "x": 500,
                        "y": 300,
                    },
                    browser_session=FakeBrowserSession(),
                )
        finally:
            await browser.close()

    assert seen["read_listed"] == ['#ship:has-text("Choose")', "#ship"]
    rec = seen["record_out"]
    assert rec["value"] == "Germany" and rec["picked_text"] == "Germany"
    assert rec["option_texts"] == BASE
    assert list(rec["before_listed"])[:2] == seen["read_listed"]
    assert out.metadata["read_locator"] == f"{FRAME} >>> #ship"  # a listed string, not an own one
    assert "   record_tier=read_locator set element=elem_1 source=listed" in _tier_lines(caplog)


@pytest.mark.parametrize(
    "frame, stability",
    [
        pytest.param('iframe[id="app-frame"]', "stable", id="named-frame"),
        pytest.param("iframe >> nth=1", "positional", id="ordinal-frame"),
    ],
)
async def test_widget_stability_follows_the_frame_hop(frame, stability):
    """bs's framed-result rule: an ordinal frame hop makes even a stable widget id positional."""
    select = MagicMock()
    select.evaluate = AsyncMock(return_value="SELECT")
    select.is_visible = AsyncMock(return_value=False)
    root = MagicMock()
    root.locator.return_value = select  # the widget's locator object too: only its handle is taken
    select.element_handle = AsyncMock(return_value=MagicMock())
    page = MagicMock()
    page.frame_locator.return_value = root
    widget = WidgetPick("id=ship_chosen", "next", {"tagName": "div", "id": "ship_chosen"})
    record_out: dict = {}
    with (
        patch(f"{REGISTRATION}.hidden_select_widget", AsyncMock(return_value=widget)),
        patch(f"{REGISTRATION}.record_choice", AsyncMock(return_value=RecordResult("recorded"))),
        patch(f"{REGISTRATION}.select_text", AsyncMock(side_effect=["", "Germany"])),
    ):
        done, _ = await _record_tier_step(
            page, f"{frame} >>> #ship", frame, "Germany", "elem_1", set(), record_out
        )

    assert done[1] == "auto_ok"
    assert (
        record_out["widget"]["locator"] == "id=ship_chosen"
    )  # in-frame: apply_record_result frames it
    assert record_out["widget"]["stability"] == stability

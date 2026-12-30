"""
The click-to-open tier waits for the dropdown THIS click opened (browser-service #40).

For a custom dropdown, ``_do_interaction_playwright`` clicks the control, waits
for an option container, then clicks the option. The wait used to take the
FIRST container of the document — a hidden menu of another dropdown, a navbar
menu, a listbox that was already showing — so the second dropdown of a page
timed out, and a visible container elsewhere could be mistaken for the one the
click opened. The option search also looked inside hidden containers.

Now the wait is for a container the click made visible: one beside the control
when its parent holds any (``nth(visible_in_parent)``), else anywhere (a portal
at the end of <body>). Options are searched only in visible containers.

Every page is ``click_to_open_dropdowns.html?shape=<key>`` — a fresh document
per test. An option click records ``"<dropdown>:<option>"`` in
``window.__picks``, so a test sees WHICH dropdown was acted on. ``None`` means
the honest answer is "not performed": nothing is picked and the step fails.
``click_to_open_dropdowns_frame.html`` hosts the same page in ``iframe#app-frame``;
the host's own ``window.__picks`` must stay empty.
"""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from playwright.async_api import async_playwright

from browser_service.agent.registration import (
    _do_interaction,
    _do_interaction_playwright,
    _option_in_opened,
    _record_tier_step,
)

pytestmark = pytest.mark.integration

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "test_locators" / "locator_fixtures"

FRAME = 'iframe[id="app-frame"]'
TOM_SELECT = {"dropdown_framework": "tom-select"}

# (shape, trigger, value, flags, expected pick — None = honest auto_failed)
MAIN_SHAPES = [
    pytest.param("one", "#size-trigger", "Large", {}, "size:Large", id="one"),
    pytest.param("two", "#colour-trigger", "Green", {}, "colour:Green", id="two-select-first"),
    pytest.param("two", "#size-trigger", "Large", {}, "size:Large", id="two-select-second"),
    pytest.param("portal-same", "#to-trigger", "Bet", {}, "to:Beta", id="portal-same-partial"),
    pytest.param("portal-same", "#to-trigger", "Beta", {}, "to:Beta", id="portal-same"),
    pytest.param("shared-parent", "#size-trigger", "Beta", {}, "size:Beta", id="shared-parent"),
    pytest.param("tom-select", "#ts2-ts-control", "Beta", TOM_SELECT, "ts2:Beta", id="tom-select"),
    pytest.param(
        "navbar-select2", "#country-trigger", "India", {}, "country:India", id="navbar-select2"
    ),
    pytest.param(
        "created-in-parent", "#size-trigger", "Large", {}, "size:Large", id="created-in-parent"
    ),
    pytest.param("delayed", "#size-trigger", "Large", {}, "size:Large", id="delayed"),
    pytest.param("shadow", "#ship", "Germany", {}, "ship:Germany", id="shadow"),
    pytest.param(
        "unrelated-visible-before",
        "#size-trigger",
        "Large",
        {},
        "size:Large",
        id="unrelated-visible-before",
    ),
    pytest.param(
        "nothing-opens-listbox-after",
        "#size-trigger",
        "Large",
        {},
        None,
        id="nothing-opens-listbox-after",
    ),
    pytest.param(
        "nothing-opens-listbox-before",
        "#size-trigger",
        "Large",
        {},
        None,
        id="nothing-opens-listbox-before",
    ),
    pytest.param(
        "portal-nothing-opens-listbox-before",
        "#size-trigger",
        "Large",
        {},
        None,
        id="portal-nothing-opens-listbox-before",
    ),
    pytest.param("opens-other-near", "#size-trigger", "Large", {}, None, id="opens-other-near"),
    pytest.param(
        "wide-parent-nothing-opens",
        "#size-trigger",
        "Large",
        {},
        None,
        id="wide-parent-nothing-opens",
    ),
    *(
        pytest.param(shape, "#size-trigger", "Large", {}, expected, id=shape)
        for shape, expected in (
            ("other-open", "size:Large"),
            ("other-open-longer", "size:Large (L)"),
            ("other-open-behind", "size:Large"),
            ("other-closes", "size:Large"),
            ("other-open-late", "size:Large"),
            ("other-open-late-options", "size:Large"),
            ("nested", "size:Large"),
            # twice the same words in the one list we opened: the first, never the other list's (bs #51)
            ("other-open-twice", "size:Large"),
            ("other-open-near-twice", "size:Large"),
            # not there, or only as a part of two options: nobody can say which
            ("other-open-two-longer", None),
            ("other-open-without", None),
        )
    ),
    # Pins an ACCEPTED COST of the design (an honest failure where main selects), not the ideal.
    pytest.param(
        "always-visible-listbox", "#lb-menu", "Large", {}, None, id="always-visible-listbox"
    ),
]

FRAME_SHAPES = [
    pytest.param("two", "#size-trigger", "Large", {}, "size:Large", id="two-select-second"),
    pytest.param("portal-same", "#to-trigger", "Beta", {}, "to:Beta", id="portal-same"),
    pytest.param("shared-parent", "#size-trigger", "Beta", {}, "size:Beta", id="shared-parent"),
    pytest.param("tom-select", "#ts2-ts-control", "Beta", TOM_SELECT, "ts2:Beta", id="tom-select"),
    pytest.param("other-open", "#size-trigger", "Large", {}, "size:Large", id="other-open"),
    pytest.param(
        "other-open-twice", "#size-trigger", "Large", {}, "size:Large", id="other-open-twice"
    ),
    pytest.param(
        "nothing-opens-listbox-after",
        "#size-trigger",
        "Large",
        {},
        None,
        id="nothing-opens-listbox-after",
    ),
    pytest.param(
        "portal-nothing-opens-listbox-before",
        "#size-trigger",
        "Large",
        {},
        None,
        id="portal-nothing-opens-listbox-before",
    ),
]


def _file_url(name: str, shape: str) -> str:
    return (FIXTURES_DIR / name).resolve().as_uri() + f"?shape={shape}"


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


async def _select(page, root, locator: str, trigger: str, value: str, **kwargs):
    await root.locator(trigger).wait_for(state="attached")
    performed: set = set()
    note, status = await _do_interaction_playwright(
        page, locator, "select", value, "elem_1", performed, **kwargs
    )
    return note, status, performed


def _assert_outcome(picks, note, status, performed, value, expected):
    assert picks == ([expected] if expected else []), note
    assert status == ("auto_ok" if expected else "auto_failed"), note
    # performed_actions is added to only on success.
    assert ("elem_1" in performed) == bool(expected), note
    if expected:
        # Which loop matched: exact when the value is the whole option text, else partial.
        loop = "exact" if value == expected.split(":")[1] else "partial"
        assert f"(click-to-open, {loop})" in note, note


@pytest.mark.parametrize("shape, trigger, value, flags, expected", MAIN_SHAPES)
async def test_main_page_select_acts_on_the_dropdown_the_click_opened(
    page, shape, trigger, value, flags, expected
):
    await page.goto(_file_url("click_to_open_dropdowns.html", shape), wait_until="load")

    note, status, performed = await _select(page, page, trigger, trigger, value, **flags)

    picks = await page.locator(":root").evaluate("() => window.__picks")
    _assert_outcome(picks, note, status, performed, value, expected)


@pytest.mark.parametrize("shape, trigger, value, flags, expected", FRAME_SHAPES)
async def test_in_frame_select_acts_on_the_dropdown_the_click_opened(
    page, shape, trigger, value, flags, expected
):
    await page.goto(_file_url("click_to_open_dropdowns_frame.html", shape), wait_until="load")
    frame = page.frame_locator(FRAME)

    note, status, performed = await _select(
        page, frame, f"{FRAME} >>> {trigger}", trigger, value, iframe_context=FRAME, **flags
    )

    picks = await frame.locator(":root").evaluate("() => window.__picks")
    _assert_outcome(picks, note, status, performed, value, expected)
    assert await page.evaluate("() => window.__picks") == [], note


# ─────────────────────────────────────────────────────────────────────────────
# The orchestrator: the record tier runs first and its click is the click-to-open tier's.
# ─────────────────────────────────────────────────────────────────────────────

REGISTRATION = "browser_service.agent.registration"
RECORD_URL = "record_tier_dropdowns.html"


def _skipped_only(caplog, reason: str) -> bool:
    """The step's only record-tier line is its skip line: the tier never ran."""
    lines = [r.getMessage() for r in caplog.records if "record_tier=" in r.getMessage()]
    return lines == [f"   record_tier=skipped reason={reason} element=elem_1"]


async def _orchestrate(page, trigger: str, value: str, *, secrets=None, record_out=None, **kwargs):
    if kwargs.pop("wait", True):
        await page.locator(trigger).wait_for(state="attached")
    performed: set = set()
    note, status, _action, sent = await _do_interaction(
        kwargs.pop("browser_session", None),
        page,
        trigger,
        "elem_1",
        kwargs.pop("element_index", None),
        {"elem_1": {"action": "select", "value": value}},
        performed,
        secrets=secrets,
        record_out=record_out,
        **kwargs,
    )
    return note, status, performed, sent


@pytest.mark.parametrize("shape, trigger, value, flags, expected", MAIN_SHAPES)
async def test_orchestrator_select_picks_what_the_click_to_open_tier_picks(
    page, shape, trigger, value, flags, expected
):
    """Same pages, through ``_do_interaction``: the record tier may take a step the click-to-open
    tier took, never a step it did not (the honest failures stay failures)."""
    await page.goto(_file_url("click_to_open_dropdowns.html", shape), wait_until="load")

    note, status, performed, _ = await _orchestrate(page, trigger, value, **flags)

    picks = await page.locator(":root").evaluate("() => window.__picks")
    assert picks == ([expected] if expected else []), note
    assert status == ("auto_ok" if expected else "auto_failed"), note
    assert ("elem_1" in performed) == bool(expected), note


async def test_a_partial_value_falls_through_with_the_record_click_shared(page):
    """'Bet' is a fragment of 'Beta': the record tier finds no whole option and leaves the step to
    the click-to-open tier, which takes the click already made (one open list, not a toggled one)."""
    await page.goto(_file_url("click_to_open_dropdowns.html", "portal-same"), wait_until="load")
    record_out: dict = {}

    note, status, _, _ = await _orchestrate(page, "#to-trigger", "Bet", record_out=record_out)

    assert await page.locator(":root").evaluate("() => window.__picks") == ["to:Beta"], note
    assert status == "auto_ok" and "(click-to-open, partial)" in note, note
    assert record_out["outcome"] == "no_match"


async def test_a_shadow_widget_whose_parent_holds_its_menu_is_scoped_into_the_shadow_root(
    page, caplog
):
    """The opener's parent (inside the shadow root) holds the menu: the scope is that parent, so the
    tier sees into the shadow root and records the pick (the record tier's own `shadow` shape, whose
    opener sits directly under the root, still falls through)."""
    await page.goto(_file_url("click_to_open_dropdowns.html", "shadow"), wait_until="load")
    record_out: dict = {}

    with caplog.at_level("INFO", logger=REGISTRATION):
        note, status, _, _ = await _orchestrate(page, "#ship", "Germany", record_out=record_out)

    assert await page.locator(":root").evaluate("() => window.__picks") == ["ship:Germany"], note
    assert status == "auto_ok" and "(record tier, recorded)" in note, note
    assert record_out["outcome"] == "recorded"
    assert "record_tier=recorded element=elem_1" in caplog.text


async def test_a_recorded_step_is_performed_and_reported_in_record_out(page, caplog):
    await page.goto(_file_url(RECORD_URL, "exact"), wait_until="load")
    record_out: dict = {}

    with caplog.at_level("INFO", logger=REGISTRATION):
        note, status, performed, sent = await _orchestrate(
            page, "#ship", "Germany", record_out=record_out
        )

    assert (status, performed, sent) == ("auto_ok", {"elem_1"}, "Germany"), note
    assert await page.evaluate("() => window.__picks") == ["ship:Germany"]
    assert record_out["outcome"] == "recorded"
    assert record_out["option_locator"] and record_out["option_typed"] is False
    assert record_out["field_name"] == "Shipping country" and record_out["shown_before"] == "Choose"
    lines = [r.getMessage() for r in caplog.records if "record_tier=" in r.getMessage()]
    assert lines == ["   record_tier=recorded element=elem_1"]


@pytest.mark.parametrize(
    "shape, value, outcome",
    [
        pytest.param("exact", "Atlantis", "option_missing", id="missing"),
        pytest.param("disabled-attr", "Germany", "option_disabled", id="disabled"),
    ],
)
async def test_a_refused_option_fails_the_step_and_names_no_value(page, shape, value, outcome):
    await page.goto(_file_url(RECORD_URL, shape), wait_until="load")
    record_out: dict = {}

    note, status, performed, _ = await _orchestrate(page, "#ship", value, record_out=record_out)

    assert (status, performed) == ("auto_failed", set()), note
    assert record_out["outcome"] == outcome
    assert value not in note and outcome in note, note
    assert await page.evaluate("() => window.__picks") == []


async def test_a_native_select_never_runs_the_record_tier(page, caplog):
    await page.goto((FIXTURES_DIR / "interaction_frame_inner.html").as_uri(), wait_until="load")
    record_out: dict = {}

    with caplog.at_level("INFO", logger=REGISTRATION):
        note, status, _, _ = await _orchestrate(page, "id=plan", "Pro", record_out=record_out)

    assert status == "auto_ok" and "(native label)" in note, note
    assert await page.locator("#plan").input_value() == "p"
    assert _skipped_only(caplog, "native_select") and record_out == {}


async def test_a_secret_select_never_runs_the_record_tier(page, caplog):
    await page.goto(_file_url(RECORD_URL, "exact"), wait_until="load")

    with caplog.at_level("INFO", logger=REGISTRATION):
        await _orchestrate(page, "#ship", "{{PIN}}", secrets={"PIN": "Germany"})

    assert _skipped_only(caplog, "secret")


class _Node:  # stands for browser-use's DOM node: only its existence matters to the orchestrator
    pass


def _session():
    session = AsyncMock()
    session.get_element_by_index = AsyncMock(return_value=_Node())
    return session


async def test_record_tier_runs_before_the_browser_use_event_and_replaces_it(page):
    """browser-use's select event would 'succeed' on this ARIA widget by JS; the tier goes first."""
    await page.goto(_file_url(RECORD_URL, "exact"), wait_until="load")
    event = AsyncMock(return_value=("event note", "auto_ok"))

    with patch(f"{REGISTRATION}._dispatch_browser_use_event", event):
        note, status, _, _ = await _orchestrate(
            page, "#ship", "Germany", browser_session=_session(), element_index=7
        )

    event.assert_not_called()
    assert status == "auto_ok" and "record tier" in note, note
    assert await page.evaluate("() => window.__picks") == ["ship:Germany"]


async def test_the_browser_use_event_still_runs_when_the_tier_falls_through(page):
    await page.goto(_file_url(RECORD_URL, "tipbox"), wait_until="load")
    event = AsyncMock(return_value=("event note", "auto_ok"))
    record_out: dict = {}

    with patch(f"{REGISTRATION}._dispatch_browser_use_event", event):
        note, status, _, _ = await _orchestrate(
            page,
            "#ship",
            "Germany",
            browser_session=_session(),
            element_index=7,
            record_out=record_out,
        )

    event.assert_awaited_once()
    assert (note, status) == ("event note", "auto_ok")
    assert record_out["outcome"] == "nothing_opened"


# ─────────────────────────────────────────────────────────────────────────────
# Round 2 of the pair-1 review: the value, Tom Select, and the one-click rule on a toggling widget.
# ─────────────────────────────────────────────────────────────────────────────


async def test_an_empty_value_never_runs_the_tier_and_keeps_todays_result(page, caplog):
    await page.goto(_file_url(RECORD_URL, "near"), wait_until="load")

    with caplog.at_level("INFO", logger=REGISTRATION):
        note, status, performed, _ = await _orchestrate(page, "#ship", "")

    assert (note, status, performed) == ("", "not_applicable", set())
    assert await page.evaluate("() => window.__picks") == []
    assert _skipped_only(caplog, "no_value")


async def test_a_padded_value_is_matched_as_the_trimmed_text(page):
    await page.goto(_file_url(RECORD_URL, "exact"), wait_until="load")
    record_out: dict = {}

    note, status, _, _ = await _orchestrate(page, "#ship", "Germany ", record_out=record_out)

    assert status == "auto_ok" and record_out["outcome"] == "recorded", note
    assert await page.evaluate("() => window.__picks") == ["ship:Germany"]


TS_CONTROL = "id=pricelist_id-ts-control"
TS_FLAGS = {"dropdown_framework": "tom-select", "select_id": "pricelist_id"}


async def test_tom_select_keeps_its_js_tiers_and_never_runs_the_tier(page, caplog):
    await page.goto((FIXTURES_DIR / "interaction_frame_inner.html").as_uri(), wait_until="load")

    with caplog.at_level("INFO", logger=REGISTRATION):
        note, status, performed, _ = await _orchestrate(
            page, TS_CONTROL, "Gold", record_out={}, **TS_FLAGS
        )

    assert status == "auto_ok" and "Tom Select JS via select_id" in note, note
    assert performed == {"elem_1"}
    assert await page.locator("#pricelist_id").input_value() == "2"
    assert await page.locator("#pricelist_id-ts-control").input_value() == ""  # nothing typed
    assert _skipped_only(caplog, "tom_select")


async def test_tom_select_in_a_frame_keeps_its_js_tiers_and_never_runs_the_tier(page, caplog):
    await page.goto((FIXTURES_DIR / "interaction_frame_outer.html").as_uri(), wait_until="load")
    frame = page.frame_locator(FRAME)
    await frame.locator("#pricelist_id").wait_for(state="attached")

    with caplog.at_level("INFO", logger=REGISTRATION):
        note, status, _, _ = await _orchestrate(
            page, f"{FRAME} >>> {TS_CONTROL}", "Gold", iframe_context=FRAME, wait=False, **TS_FLAGS
        )

    assert status == "auto_ok", note
    assert await frame.locator("#pricelist_id").input_value() == "2"
    assert await frame.locator("#pricelist_id-ts-control").input_value() == ""
    assert _skipped_only(caplog, "tom_select")


async def test_the_opener_is_clicked_once_on_a_widget_that_toggles(page):
    """The record tier's own ``shadow`` widget toggles its list on every click, and the tier cannot
    see into it: a second opener click (a fresh one in Tier 2) would close it again."""
    await page.goto(_file_url(RECORD_URL, "shadow"), wait_until="load")
    record_out: dict = {}

    note, status, _, _ = await _orchestrate(page, "#ship", "Germany", record_out=record_out)

    assert record_out["outcome"] == "nothing_opened"
    assert status == "auto_ok" and "(click-to-open, exact)" in note, note
    assert await page.evaluate("() => window.__picks") == ["ship:Germany"]


async def test_a_native_select_takes_no_container_counts():
    """Read the tag first: a native select then makes exactly today's calls (no Tier 2 counts)."""
    loc = MagicMock()
    loc.evaluate = AsyncMock(return_value="SELECT")
    loc.is_visible = AsyncMock(return_value=True)
    page = MagicMock()
    page.locator.return_value = loc

    assert await _record_tier_step(page, "id=plan", None, "Pro", "elem_1", set(), None) == (
        None,
        None,
    )
    loc.locator.assert_not_called()
    assert page.locator.call_count == 1


async def test_a_scope_lost_after_the_list_opened_leaves_the_step_to_the_click_to_open_tier(page):
    """The list opened, then the opener's parent was replaced: the tier cannot judge the new one, so
    it never refuses; Tier 2 re-resolves the live parent and picks, as it does without the tier."""
    await page.goto(_file_url(RECORD_URL, "late-rerender"), wait_until="load")
    record_out: dict = {}

    note, status, _, _ = await _orchestrate(page, "#ship", "Germany", record_out=record_out)

    assert record_out["outcome"] == "nothing_opened"
    assert status == "auto_ok" and "(click-to-open, exact)" in note, note
    assert await page.evaluate("() => window.__picks") == ["ship:Germany"]


@pytest.mark.parametrize("value, how", [("Rio", "exact"), ("Ri", 2), ("Oslo", 0)])
async def test_lists_that_change_places_are_not_mixed_up(page, value, how):
    """The page moves its lists all the time. The option comes from the list the click opened, never from the one that
    stood open before, also when that one holds the only such option."""
    await page.set_content(
        "<div><ul id=old role=listbox><li role=option>Rio</li><li role=option>Oslo</li></ul></div>"
    )
    before = await page.locator("#old").element_handles()
    await page.evaluate("""() => {
        const own = old.cloneNode(true);
        own.id = 'own';
        own.lastElementChild.textContent = 'Riga';
        old.after(own);
        setInterval(() => old.parentNode.append(old.parentNode.firstElementChild), 1);
    }""")
    for _ in range(1 if how != "exact" else 20):
        option, said = await _option_in_opened(page, before, value)
        assert said == how
        if option:
            assert await option.evaluate("(o) => o.parentElement.id") == "own"


async def test_an_option_a_web_component_draws_is_in_its_list(page):
    await page.set_content("<div id=at></div>")
    await page.evaluate("""() => {
        at.innerHTML = '<ul role=listbox style=display:block><li role=option><x-text></x-text></li></ul>';
        at.querySelector('x-text').attachShadow({mode: 'open'}).innerHTML = '<b>Rio</b>';
    }""")
    option, how = await _option_in_opened(page, [], "Rio")
    assert how == "exact" and await option.inner_text() == "Rio"


async def test_a_non_select_step_value_is_not_normalised(page):
    """Only a select step reads its value as text: another action's value is left alone."""
    performed: set = set()
    await page.set_content("<input id='t'>")

    _note, status, _action, _sent = await _do_interaction(
        None, page, "#t", "elem_1", None, {"elem_1": {"action": "input", "value": 123}}, performed
    )

    assert status in (
        "auto_ok",
        "auto_partial",
        "auto_failed",
    )  # the call returned; no split on an int

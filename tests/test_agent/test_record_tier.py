"""
The dropdown record tier clicks the option it saw appear and proves a locator for it (agent/record_tier.py).

Every page is ``record_tier_dropdowns.html?shape=<key>`` — a fresh document per test, two fields
("country", "ship"), the tests act on ``#ship``. An option click records ``"<field>:<option>"`` in
``window.__picks``, so a test sees WHICH option, if any, was really chosen. ``recorded`` outcomes are
replayed on a fresh page the way a generated test would: click the opener, press ControlOrMeta+A and
insert the text when the tier typed, click the option locator.

``quote`` and ``backslash``: bs's #43 / #60 quoting refuses a value Robot would change (both quote kinds,
a backslash), so every locator candidate is skipped — the option is still clicked, by handle.
"""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from playwright.async_api import async_playwright

from browser_service.agent.record_tier import (
    SNAP_AFTER_JS,
    SNAP_JS,
    TODAY_ROUTES,
    record_choice,
    shows,
    shows_other,
)
from browser_service.locators.frame_locator import strip_frame

pytestmark = pytest.mark.integration

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "test_locators" / "locator_fixtures"
FRAME = 'iframe[id="app-frame"]'
OPENER = "#ship"

# (shape, value, outcome, expected pick — None = nothing picked, typed)
SHAPES = [
    pytest.param("exact", "Germany", "recorded", "ship:Germany", False, id="exact"),
    pytest.param("near", "Germany", "recorded", "ship:Germany (DE)", False, id="near"),
    pytest.param("twonear", "Germany", "no_match", None, False, id="twonear"),
    pytest.param("case", "Germany", "recorded", "ship:GERMANY", False, id="case"),
    pytest.param("partial", "Bet", "no_match", None, False, id="partial"),
    pytest.param(
        "quote", 'O\'Brien "Q"', "no_unique_locator", 'ship:O\'Brien "Q"', False, id="quote"
    ),
    pytest.param(
        "backslash", "$5 \\ Plan", "no_unique_locator", "ship:$5 \\ Plan", False, id="backslash"
    ),
    pytest.param("disabled-attr", "Germany", "option_disabled", None, False, id="disabled-attr"),
    pytest.param("disabled-class", "Germany", "option_disabled", None, False, id="disabled-class"),
    pytest.param(
        "disabled-inner-link", "Germany", "option_disabled", None, False, id="disabled-inner-link"
    ),
    pytest.param("exact", "Atlantis", "option_missing", None, False, id="missing"),
    pytest.param("tipbox", "Germany", "nothing_opened", None, False, id="tipbox"),
    # the opener's parent holds a hidden container; the same-text list the click shows is elsewhere
    pytest.param("other-list", "Germany", "nothing_opened", None, False, id="other-list"),
    # the click re-renders the scope parent: the search must not widen to the visible same-text list elsewhere
    pytest.param("rerender", "Germany", "nothing_opened", None, False, id="rerender"),
    # ... and when it is replaced AFTER the list opened: a fall-through, never a refusal
    pytest.param("late-rerender", "Germany", "nothing_opened", None, False, id="late-rerender"),
    pytest.param("search", "Germany", "recorded", "ship:Germany", True, id="search"),
    # a role=combobox search still refuses an option its list proves absent
    pytest.param("search", "Atlantis", "option_missing", None, True, id="search-missing"),
    # an input that declares no popup (or backs its list with a native datalist) is never typed in
    pytest.param("datalist", "Paris", "nothing_opened", None, False, id="datalist"),
    pytest.param("plaininput", "Paris", "nothing_opened", None, False, id="plain-input"),
    # a plain text input whose click lists only SOME options is no proof the option is missing: a fall-through
    pytest.param("suggest", "Paris", "nothing_opened", None, False, id="suggest-partial"),
    pytest.param("suggest", "Atlantis", "nothing_opened", None, False, id="suggest-absent"),
    # ... but an option it lists and disables is still refused
    pytest.param("suggest-dis", "Paris", "option_disabled", None, False, id="suggest-disabled"),
    # a READ-ONLY input opener cannot be filled, so today's path fails there too: its full list stays refusal evidence
    pytest.param("readonly", "Atlantis", "option_missing", None, False, id="readonly-missing"),
    pytest.param("readonly", "Germany", "recorded", "ship:Germany", False, id="readonly-recorded"),
    pytest.param("delay-300", "Germany", "recorded", "ship:Germany", False, id="delay-300"),
    pytest.param("delay-1200", "Germany", "recorded", "ship:Germany", False, id="delay-1200"),
    pytest.param("delay-2500", "Germany", "recorded", "ship:Germany", False, id="delay-2500"),
    pytest.param(
        "unrelated-visible", "Germany", "recorded", "ship:Germany", False, id="unrelated-visible"
    ),
    pytest.param("two-same", "Germany", "recorded", "ship:Germany", False, id="two-same"),
    pytest.param("sentence", "Germany", "recorded", "ship:Germany", False, id="sentence"),
    pytest.param("highlight", "Germany", "no_match", None, False, id="highlight"),
    pytest.param("aria-live", "Atlantis", "option_missing", None, False, id="aria-live"),
    pytest.param("shadow", "Germany", "nothing_opened", None, False, id="shadow"),
    # today's own code routes decide, read-only: browser-use's select matches an option's text or data-value inside
    # the opener (a role=listbox / combobox, a class dropdown, a native select up to 4 levels down), even a hidden one;
    # Playwright's select_option retargets to a label's control. A value they find is no refusal: no_match
    pytest.param("reach-listbox", "de", "no_match", None, False, id="reach-listbox-code"),
    pytest.param("reach-combobox", "de", "no_match", None, False, id="reach-combobox-code"),
    pytest.param("reach-dropdown", "de", "no_match", None, False, id="reach-dropdown-code"),
    pytest.param("reach-select", "de", "no_match", None, False, id="reach-select-code"),
    pytest.param("reach-hidden-text", "Atlantis", "no_match", None, False, id="reach-hidden-text"),
    pytest.param("reach-label", "de", "no_match", None, False, id="reach-label-select"),
    # ... the same openers still refuse a value none of those routes holds
    pytest.param(
        "reach-listbox", "Atlantis", "option_missing", None, False, id="reach-listbox-missing"
    ),
    pytest.param(
        "reach-select", "Atlantis", "option_missing", None, False, id="reach-select-missing"
    ),
    pytest.param(
        "reach-label", "Atlantis", "option_missing", None, False, id="reach-label-missing"
    ),
    # a data-value code on an option of a list OUTSIDE the opener is in no route's reach: refused
    pytest.param("code-data", "de", "option_missing", None, False, id="code-outside-reach"),
    # react-select: the wrapper around the typed input echoes the text as data-value; that is no option
    pytest.param("rs-wrapper", "Atlantis", "option_missing", None, True, id="rs-wrapper-missing"),
    # a box that already holds "Canada": the typed value replaces it (as Fill Text does), never "CanadaGermany"
    pytest.param(
        "search-prefilled", "Germany", "recorded", "ship:Germany", True, id="prefilled-box"
    ),
    pytest.param(
        "search-prefilled", "Atlantis", "option_missing", None, True, id="prefilled-box-missing"
    ),
    # two new exact options: ambiguous, nothing is clicked
    pytest.param("two-exact", "Germany", "no_match", None, False, id="two-exact"),
    # rows visible before the click, re-labelled by it so two read "Germany": ambiguous, never a refusal
    pytest.param("relabel", "Germany", "no_match", None, False, id="relabelled-rows"),
    # Playwright drops soft hyphens when it normalises text: a select option "Ger-soft-hyphen-many" is "Germany" to select_option
    pytest.param(
        "reach-label-shy", "Germany", "no_match", None, False, id="label-select-soft-hyphen"
    ),
    # ... and a listed option "Ger-soft-hyphen-many" is the exact text "Germany" to Tier 2's get_by_text
    pytest.param(
        "shy-list",
        "Germany",
        "recorded",
        "ship:Ger\N{SOFT HYPHEN}many",
        False,
        id="list-soft-hyphen",
    ),
    # Playwright normalises the needle too: the value and the option may each carry an invisible character
    pytest.param("reach-button", "Germany", "recorded", "ship:Germany", False, id="plain-button"),
    pytest.param(
        "shy-both",
        "Ger\N{SOFT HYPHEN}many",
        "recorded",
        "ship:Ger\N{SOFT HYPHEN}many",
        False,
        id="soft-hyphen-both",
    ),
    pytest.param(
        "zwsp-both",
        "Ger\N{ZERO WIDTH SPACE}many",
        "recorded",
        "ship:Ger\N{ZERO WIDTH SPACE}many",
        False,
        id="zero-width-space-both",
    ),
    pytest.param(
        "reach-button",
        "Ger\N{SOFT HYPHEN}many",
        "recorded",
        "ship:Germany",
        False,
        id="soft-hyphen-value-only",
    ),
]
RECORDED = [p for p in SHAPES if p.values[2] == "recorded"]


def _url(name: str, shape: str) -> str:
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


async def _open(page, shape: str):
    await page.goto(_url("record_tier_dropdowns.html", shape), wait_until="load")
    await page.locator(OPENER).wait_for(state="attached")


@pytest.mark.parametrize("shape, value, outcome, pick, typed", SHAPES)
async def test_record_outcome(page, shape, value, outcome, pick, typed):
    await _open(page, shape)

    res = await record_choice(page, page, page.locator(OPENER), value, None, opener_selector=OPENER)

    assert res.outcome == outcome, res
    assert await page.evaluate("() => window.__picks") == ([pick] if pick else [])
    assert res.clicked is True
    assert res.option_typed is typed
    assert (res.option_locator is not None) == (outcome == "recorded")
    assert res.shown_before == "Choose" or shape in (
        "search",
        "rs-wrapper",
        "search-prefilled",
        "datalist",
        "plaininput",
        "suggest",
        "suggest-dis",
        "readonly",
    )
    if shape not in ("tipbox", "shadow"):
        # A refusal presses Escape; a pick closes the list; a no_match / fall-through leaves it.
        if outcome in ("option_disabled", "option_missing", "recorded", "no_unique_locator"):
            assert await page.evaluate("() => window.__listOpen()") is False


@pytest.mark.parametrize("shape, value, outcome, pick, typed", RECORDED)
async def test_recorded_locator_replays(page, shape, value, outcome, pick, typed):
    await _open(page, shape)
    res = await record_choice(page, page, page.locator(OPENER), value, None, opener_selector=OPENER)
    assert res.outcome == "recorded", res

    await _open(page, shape)  # a fresh document, as a generated test would run
    await page.locator(OPENER).click()
    if res.option_typed:
        # the generated test replaces the box's text too
        await page.keyboard.press("ControlOrMeta+A")
        await page.keyboard.insert_text(value)
    await page.locator(res.option_locator).click(timeout=5000)

    assert await page.evaluate("() => window.__picks") == [pick]


async def test_field_name_is_read_from_the_opener(page):
    await _open(page, "exact")
    res = await record_choice(page, page, page.locator(OPENER), "Germany", None)
    assert res.field_name == "Shipping country"
    # no opener_selector: the opener-scoped candidate is skipped, a recorded locator still exists
    assert res.outcome == "recorded" and res.option_locator


async def test_frame_copy_is_prefixed_and_replays(page):
    await page.goto(_url("record_tier_dropdowns_frame.html", "exact"), wait_until="load")
    root = page.frame_locator(FRAME)
    await root.locator(OPENER).wait_for(state="attached")

    res = await record_choice(page, root, root.locator(OPENER), "Germany", FRAME)

    assert res.outcome == "recorded", res
    assert res.option_locator.startswith(f"{FRAME} >>> "), res.option_locator
    assert await root.locator(":root").evaluate("() => window.__picks") == ["ship:Germany"]
    assert await page.evaluate("() => window.__picks") == []

    await page.goto(_url("record_tier_dropdowns_frame.html", "exact"), wait_until="load")
    await root.locator(OPENER).click()
    await root.locator(strip_frame(res.option_locator, FRAME)).click(timeout=5000)
    assert await root.locator(":root").evaluate("() => window.__picks") == ["ship:Germany"]


async def test_unreachable_opener_is_frame_unreachable_and_never_clicks(page):
    await _open(page, "exact")
    res = await record_choice(page, page, page.locator("#nope", has_text="x"), "Germany", None)
    assert res.outcome == "frame_unreachable"
    assert res.clicked is False


async def test_field_name_skips_the_openers_own_id_in_aria_labelledby(page):
    """The ARIA listbox-button pattern names the button by ``label self``: the shown value must not
    become part of the field's name."""
    await _open(page, "selflabel")
    res = await record_choice(
        page, page, page.locator(OPENER), "Germany", None, opener_selector=OPENER
    )
    assert res.field_name == "Shipping country"
    assert res.outcome == "recorded", res


async def test_logs_hold_the_exception_type_never_its_message(page, caplog):
    """A Playwright error text can name the candidate locator, which holds the value."""
    await _open(page, "exact")
    loc = MagicMock(wraps=page.locator(OPENER))
    loc.click = AsyncMock(
        side_effect=RuntimeError('waiting for role=option[name="Germany-MARKER"]')
    )

    with caplog.at_level("DEBUG", logger="browser_service.agent.record_tier"):
        res = await record_choice(page, page, loc, "Germany-MARKER", None, opener_selector=OPENER)

    assert res.outcome == "click_failed"
    assert "RuntimeError" in caplog.text and "MARKER" not in caplog.text


@pytest.mark.parametrize("shape", ["datalist", "plaininput", "suggest"])
async def test_an_input_without_a_popup_is_left_untyped(page, shape):
    await _open(page, shape)

    await record_choice(page, page, page.locator(OPENER), "Paris", None, opener_selector=OPENER)

    assert await page.locator(OPENER).input_value() == ""


@pytest.mark.parametrize(
    "shape, value", [("reach-listbox", "de"), ("two-exact", "Germany"), ("twonear", "Germany")]
)
async def test_a_fall_through_leaves_the_list_open_and_picks_nothing(page, shape, value):
    """A named code and an ambiguous match both hand the step on: no Escape, no option click."""
    await _open(page, shape)

    res = await record_choice(page, page, page.locator(OPENER), value, None, opener_selector=OPENER)

    assert res.outcome == "no_match" and res.clicked is True
    assert await page.evaluate("() => window.__listOpen()") is True
    assert await page.evaluate("() => window.__picks") == []


async def test_the_option_is_clicked_by_the_handle_that_was_proved(page):
    """The list re-renders between the proof and the click: a same-text node now sits where the
    selector points, but it is not the option that was proved, so nothing is clicked."""
    await _open(page, "exact")

    async def proved_then_rerendered(root, handle, opener_selector, info, text):
        await handle.evaluate(
            """e => { const n = e.cloneNode(true);
              n.addEventListener('click', () => window.__picks.push('ship:rerendered'));
              e.replaceWith(n); }"""
        )
        return f"role=option[name={text!r}]".replace("'", '"')

    with patch("browser_service.agent.record_tier._option_locator", proved_then_rerendered):
        res = await record_choice(
            page, page, page.locator(OPENER), "Germany", None, opener_selector=OPENER
        )

    assert res.outcome == "click_failed" and res.option_locator is None
    assert await page.evaluate("() => window.__picks") == []


async def test_the_select_check_reads_a_select_in_an_xhtml_document(page, tmp_path):
    """XHTML keeps a tag's case, so ``tagName`` of a select is "select": the label's select must still be found."""
    doc = tmp_path / "page.xhtml"
    doc.write_text(
        '<html xmlns="http://www.w3.org/1999/xhtml"><body><label><div id="ship">Choose</div>'
        '<select style="display:none"><option value="de">Deutschland</option></select></label></body></html>',
        encoding="utf-8",
    )
    await page.goto(doc.as_uri(), wait_until="load")
    assert await page.evaluate("() => document.getElementById('ship').nodeName") == "div"

    assert await page.locator(OPENER).evaluate(TODAY_ROUTES, "de") is True
    assert await page.locator(OPENER).evaluate(TODAY_ROUTES, "Atlantis") is False


async def test_the_typed_value_replaces_the_text_already_in_the_box(page):
    """The pick happens while the box reads "Germany" alone, not "CanadaGermany"."""
    await _open(page, "search-prefilled")
    assert await page.locator(OPENER).input_value() == "Canada"

    res = await record_choice(page, page, page.locator(OPENER), "Germany", None, OPENER)

    assert res.outcome == "recorded" and res.option_typed is True
    assert await page.evaluate("() => window.__boxAtPick") == "Germany"


# --- captured before the opener click / with the hit, for the read proof of a recorded pick ---

TEXT_OPENER = 'text="Polygon" >> visible=true >> nth=1'


@pytest.mark.parametrize(
    "shape, opener, value, pick",
    [
        ("textonly3", TEXT_OPENER, "Triangle", "w1:Triangle"),
        ("blindinput", OPENER, "Germany", "ship:Germany"),
        ("keptlist", OPENER, "Germany", "ship:Germany"),
        ("fadinglist", OPENER, "Germany", "ship:Germany"),
        ("listboxvalue", OPENER, "Germany", "ship:Germany"),
        ("presetvalue", OPENER, "Germany", "ship:Germany"),
        ("darkred", OPENER, "Dark Red", "ship:Dark Red"),
        ("long600", OPENER, "Germany", "ship:Germany"),
    ],
)
async def test_read_after_choice_shapes_record_their_pick(page, shape, opener, value, pick):
    await page.goto(_url("record_tier_dropdowns.html", shape), wait_until="load")
    await page.locator(opener).wait_for(state="attached")

    res = await record_choice(page, page, page.locator(opener), value, None, opener_selector=opener)

    assert res.outcome == "recorded", res
    assert await page.evaluate("() => window.__picks") == [pick]


async def test_option_texts_are_the_opened_lists_options(page):
    await _open(page, "exact")
    res = await record_choice(page, page, page.locator(OPENER), "Germany", None, OPENER)
    assert res.outcome == "recorded", res
    assert res.option_texts == ["India", "Canada", "Germany", "Brazil"]


async def test_option_texts_are_capped_at_500(page):
    await _open(page, "long600")
    res = await record_choice(page, page, page.locator(OPENER), "Germany", None, OPENER)
    assert res.outcome == "recorded", res
    assert len(res.option_texts) == 500
    assert res.option_texts[:4] == ["Option 1", "Option 2", "Germany", "Option 4"]


@pytest.mark.parametrize("shape", ["rolelessfade", "rolelessfade-span"])
async def test_option_texts_of_a_roleless_list_are_the_hits_peers(page, shape):
    """Fomantic UI's div.menu > div.item carries no role: the hit is a role-less element, and its options are
    its same-tag siblings (a span hit: those of its parent)."""
    await _open(page, shape)
    res = await record_choice(page, page, page.locator(OPENER), "Germany", None, OPENER)
    assert res.outcome == "recorded", res
    assert res.option_texts == ["India", "Canada", "Germany", "Brazil"]


async def test_picked_text_is_the_hits_text(page):
    await _open(page, "near")
    res = await record_choice(page, page, page.locator(OPENER), "Germany", None, OPENER)
    assert res.outcome == "recorded", res
    assert res.picked_text == "Germany (DE)"


async def test_before_listed_reads_each_listed_candidate_before_the_click(page):
    """Every fixture opener is ``#ship``, a stable id, so no shape has an empty own safe list: this one has no
    field name, so its own list is ``[id="ship"]`` alone. Keys: the listed strings, then the own list."""
    await _open(page, "disabled-class")
    listed = [OPENER, ".box", OPENER]  # ".box" counts 2; a repeat keeps its first place
    res = await record_choice(page, page, page.locator(OPENER), "Canada", None, OPENER, listed)
    assert res.outcome == "recorded", res
    # the pick changed the opener: the reads are older
    assert await page.locator(OPENER).inner_text() == "Canada"
    assert res.before_listed == {OPENER: "Choose", ".box": None, '[id="ship"]': "Choose"}
    assert list(res.before_listed) == [OPENER, ".box", '[id="ship"]']


async def test_snapshot_holds_node_inner_and_parents_before_the_click(page):
    """The opener holds <div><div><select hidden>; the pick replaces its content with the option text."""
    await _open(page, "reach-select")
    res = await record_choice(page, page, page.locator(OPENER), "Germany", None, OPENER)
    assert res.outcome == "recorded", res

    snap = await page.locator(":root").evaluate(SNAP_JS)
    assert [s["kind"] for s in snap] == ["node", "inner", "inner", "parent", "parent"]
    assert snap[0] == {"kind": "node", "tag": "DIV", "read": "Choose"}
    assert not {s["tag"] for s in snap} & {"SELECT", "OPTION", "BODY"}

    after = await page.locator(":root").evaluate(SNAP_AFTER_JS)
    assert [a["connected"] for a in after] == [True, False, False, True, True]
    assert after[0] == {"connected": True, "shadow": False, "read": "Germany", "all": "Germany"}


def test_shows_whole_word_any_case():
    assert shows("GERMANY (DE)", "Germany")
    assert shows("East Germany", "Germany")
    assert shows("Dark Red", "Dark  Red")  # the value's spaces are collapsed
    assert shows("$5.00 off", "$5.00")
    assert not shows("Germanys", "Germany")
    assert not shows("Inactive", "Active")
    assert not shows("5x00", "5.00")  # a metacharacter is literal
    assert not shows(None, "Germany")
    assert not shows("", "Germany")
    assert not shows("Germany", " ")


def test_shows_other_ignores_text_inside_the_picked_option():
    assert shows_other("Dark Red", "Dark Red", ["Red", "Dark Red"]) is False
    base = ["India", "Canada", "Germany", "Brazil"]
    assert shows_other("India India Canada Germany", "Germany", base) is True
    assert shows_other("Germany (DE)", "Germany (DE)", ["India", "Germany (DE)"]) is False
    # the text's lines are joined before the check
    assert shows_other("Dark\nRed", "Red", ["Red", "Dark Red"]) is True
    assert shows_other(None, "Germany", ["India"]) is False

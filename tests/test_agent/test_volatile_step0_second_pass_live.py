"""The second pass after a volatile STEP 0 answer, on real Chromium (NLRF weekly d23, jQuery UI autocomplete).

jQuery UI numbers each suggestion wrapper from one page-wide counter (``ui-id-N``) and every draw
empties the list and numbers 3 new wrappers. d23's agent drew the "ind" list twice, so "India" was
``ui-id-6``; a test run draws it once, India is ``ui-id-3`` and ``#ui-id-6`` matches nothing. STEP 0
shipped ``#ui-id-6`` because no stable element-data candidate validated; the second pass searches
again without STEP 0 and ships ``text="India"`` when it is STABLE and the same element.

Both directions:
- the fix: draw twice, click India → a stable locator that counts 1 on a page drawn ONCE (with no agent
  candidate, and with d23's own path: the agent candidate ``id=ui-id-6`` proven, then demoted);
- never worse: "India" also sits in the live region (text not unique) → the volatile id is kept, and a
  read step never runs the second pass.

The unit tests (mocked cascade) are in test_volatile_step0_second_pass.py.

    pytest tests/test_agent/test_volatile_step0_second_pass_live.py -m fixture
"""

from unittest.mock import AsyncMock, patch

import pytest
from playwright.async_api import async_playwright

from browser_service import locators
from browser_service.agent import actions
from browser_service.agent.actions import find_unique_locator_action
from browser_service.config import config
from browser_service.locators.validation import convert_to_playwright_locator

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

# d23 run 3ee3d3b9's description; the "ind" list on run 08182954's failure screenshot.
DESCRIPTION = "'India' option in the autocomplete suggestions list below the input field"
SUGGESTIONS = ["British Indian Ocean Territory", "India", "Indonesia"]
DRAWN_TWICE_ID = "ui-id-6"  # draw 1 → ui-id-2..4, draw 2 → ui-id-5..7

# jQuery UI 1.14.1's DOM: list ui-id-1 made at load, li.ui-menu-item > div.ui-menu-item-wrapper#ui-id-N,
# and a visually hidden div[role=status] live region whose text each draw replaces.
PAGE = """<!doctype html>
<html><head><style>
  .ui-helper-hidden-accessible { border: 0; clip: rect(0 0 0 0); height: 1px; margin: -1px;
    overflow: hidden; padding: 0; position: absolute; width: 1px; }
  .ui-menu { list-style: none; margin: 0; padding: 0; width: 320px; border: 1px solid #c5c5c5; }
  .ui-menu-item-wrapper { padding: 3px 1em; cursor: pointer; }
</style></head><body>
<fieldset><legend>Suggession Class Example</legend>
  <input id="autocomplete" type="text" placeholder="Select Countries" class="inputs ui-autocomplete-input"
         autocomplete="off" value="ind">
  <ul id="ui-id-1" tabindex="0" class="ui-menu ui-widget ui-widget-content ui-autocomplete ui-front"></ul>
</fieldset>
<div role="status" aria-live="assertive" aria-relevant="additions" class="ui-helper-hidden-accessible"></div>
<script>
  let uuid = 1;  // ui-id-1 = the list
  function say(text) {
    const msg = document.createElement("div");
    msg.textContent = text;
    document.querySelector("[role=status]").replaceChildren(msg);
  }
  function draw(labels) {
    const list = document.getElementById("ui-id-1");
    list.replaceChildren();
    for (const label of labels) {
      const li = document.createElement("li");
      li.className = "ui-menu-item";
      const wrapper = document.createElement("div");
      wrapper.id = "ui-id-" + (++uuid);
      wrapper.tabIndex = -1;
      wrapper.className = "ui-menu-item-wrapper";
      wrapper.textContent = label;
      li.appendChild(wrapper);
      list.appendChild(li);
    }
    say(labels.length + " results are available, use up and down arrow keys to navigate.");
  }
</script>
</body></html>"""

# browser-use-style element_data for the INDEXED element, absolute xpath included
# (same reader as test_action_fit_candidate_live.py).
INDEXED_DATA_JS = """(el) => {
    const parts = [];
    for (let n = el; n && n.nodeType === 1; n = n.parentElement) {
        let i = 1;
        for (let s = n.previousElementSibling; s; s = s.previousElementSibling) {
            if (s.tagName === n.tagName) i++;
        }
        parts.unshift(n.tagName.toLowerCase() + '[' + i + ']');
    }
    return {
        tagName: el.tagName.toLowerCase(),
        id: el.id || "",
        className: (typeof el.className === 'string') ? el.className : "",
        placeholder: el.getAttribute('placeholder') || "",
        parentClassName: (el.parentElement && typeof el.parentElement.className === 'string')
            ? el.parentElement.className : "",
        textContent: (el.textContent || "").trim().slice(0, 80),
        xpath: parts.join('/'),
    };
}"""

REPLACED = "(signal: volatile-step0-replaced)"
KEPT = "(signal: volatile-step0-kept)"


@pytest.fixture
async def browser():
    async with async_playwright() as p:
        b = await p.chromium.launch(headless=True)
        try:
            yield b
        finally:
            await b.close()


@pytest.fixture(autouse=True)
def action_fit_on(caplog):
    caplog.set_level("INFO", logger="browser_service.agent.actions")
    with patch.object(config.locator, "enable_action_fit", True):
        yield


async def _page(browser, draws: int, live_region_says: str | None = None):
    ctx = await browser.new_context(viewport={"width": 1280, "height": 900})
    page = await ctx.new_page()
    await page.set_content(PAGE, wait_until="domcontentloaded")
    for _ in range(draws):
        await page.evaluate("(labels) => draw(labels)", SUGGESTIONS)
    if live_region_says is not None:  # what a hover / arrow key on an item writes there
        await page.evaluate("(text) => say(text)", live_region_says)
    return page


async def _locate(page, action: str, candidate: str | None):
    """One call as registration.py makes it for an indexed element (d23: idx 2337 → element_data)."""
    target = page.locator(f"#{DRAWN_TWICE_ID}")
    assert await target.text_content() == "India"  # the fixture draws what d23 drew
    box = await target.bounding_box()
    assert box
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    return await find_unique_locator_action(
        x=x,
        y=y,
        element_id="elem_2",
        element_description=DESCRIPTION,
        expected_text="India",
        candidate_locator=candidate,
        element_data=await target.evaluate(INDEXED_DATA_JS),
        page=page,
        is_collection=None,
        action=action,
        vision_point=(int(x), int(y)),
        pointed_by_index=True,
    )


async def _fresh_count(browser, locator: str) -> tuple[int, str | None]:
    """The test run's page: the list drawn ONCE. (count, text of the single match)."""
    page = await _page(browser, draws=1)
    matches = page.locator(convert_to_playwright_locator(locator)[0])
    count = await matches.count()
    return count, (await matches.text_content() if count == 1 else None)


# (agent candidate, the volatile answer shipped today): STEP 0's css id, or the demoted candidate
# that _settle_action_fit falls back to.
CANDIDATES = [
    pytest.param(None, f"#{DRAWN_TWICE_ID}", id="no-agent-candidate"),
    pytest.param(  # d23's path, 7 of 7 runs
        f"id={DRAWN_TWICE_ID}", f"id={DRAWN_TWICE_ID}", id="demoted-agent-candidate"
    ),
]


@pytest.mark.parametrize("candidate, today", CANDIDATES)
async def test_a_click_ships_a_stable_locator_that_finds_india_on_a_fresh_page(
    browser, caplog, candidate, today
):
    page = await _page(browser, draws=2)
    out = await _locate(page, "click", candidate)
    assert out["found"] is True
    assert out["best_locator"] == 'text="India"'
    assert out["stability"] == "stable"
    assert "step0_volatile" not in out
    assert REPLACED in caplog.text
    assert KEPT not in caplog.text
    if candidate:  # d23's path: the candidate was proven, then demoted for its volatile id
        assert "(signal: candidate-demoted)" in caplog.text
    assert await _fresh_count(browser, out["best_locator"]) == (1, "India")
    assert await _fresh_count(browser, f"#{DRAWN_TWICE_ID}") == (0, None)  # what d23 shipped


@pytest.mark.parametrize("candidate, today", CANDIDATES)
async def test_control_without_the_second_pass_the_volatile_id_ships(
    browser, caplog, candidate, today
):
    """The fixture reproduces d23: with the second pass switched off, the counter id ships."""
    page = await _page(browser, draws=2)
    with patch.object(
        actions, "_settle_volatile_step0", AsyncMock(side_effect=lambda step0, *a: step0)
    ):
        out = await _locate(page, "click", candidate)
    assert out["found"] is True
    assert out["best_locator"] == today
    assert out["stability"] == "volatile"
    assert await _fresh_count(browser, out["best_locator"]) == (0, None)


@pytest.mark.parametrize("candidate, today", CANDIDATES)
async def test_india_also_in_the_live_region_keeps_the_volatile_id(
    browser, caplog, candidate, today
):
    """Never worse: text="India" is not unique (the hidden live region holds it too), so the
    second pass finds only a positional answer and today's volatile id ships."""
    page = await _page(browser, draws=2, live_region_says="India")
    out = await _locate(page, "click", candidate)
    assert out["found"] is True
    assert out["best_locator"] == today
    assert out["stability"] == "volatile"
    assert "step0_volatile" not in out
    assert KEPT in caplog.text
    assert "found only a positional locator" in caplog.text
    assert REPLACED not in caplog.text


async def test_a_read_step_never_runs_the_second_pass(browser, caplog):
    """On the page where a click gets text="India", a read does not search again (bs #31: a
    text search returns the value-holding locator)."""
    page = await _page(browser, draws=2)
    search = AsyncMock(wraps=locators.find_unique_locator_at_coordinates)
    with patch.object(locators, "find_unique_locator_at_coordinates", search):  # imported per call
        out = await _locate(page, "get_text", None)
    assert search.await_count >= 1
    assert all(not c.kwargs.get("skip_element_data_step") for c in search.await_args_list)
    assert out["best_locator"] == f"#{DRAWN_TWICE_ID}"  # today's answer for a read
    assert "step0_volatile" not in out
    assert REPLACED not in caplog.text
    assert KEPT not in caplog.text

"""One log line per shipped locator says what it resolves to (signal ``shipped-element``), to read wrong picks.

Tag, id, the first 40 characters of its text and its box, read BEFORE the step acts (a click may leave the
page). A password field, a secret-marked field and a step that types an org secret get no line; a typed value
is never read, and a text that repeats an org secret is left out.
"""

import logging
from unittest.mock import AsyncMock, patch

import pytest

from browser_service.agent import registration
from browser_service.agent.registration import _shipped_element, register_custom_actions
from tests.test_agent.test_vision_escalation import (
    FakeAgent,
    FakeBrowserSession,
    _fake_playwright,
)

SECRET = "Zq131-made-up-7"
LONG = "sk-" + "0123456789" * 10
SECRETS = {"KEY": SECRET, "LONG": LONG}
FOUND = {"found": True, "best_locator": "id=ok", "validated": True}
MISS = {"found": False, "error": "Could not find unique locator"}
READ_OUT = "<button> id='ok' text='Save' box=(1, 2, 30, 40)"


async def _handled(result, caplog, value="", read=READ_OUT):
    """The shipped-element lines of one call on a click step, and what ran in which order."""
    order = []

    async def shipped(*args):
        order.append("read")
        return read

    async def interact(*args, **kwargs):
        order.append("act")
        return "", "not_applicable", "click", ""

    agent = FakeAgent()
    step = {"id": "elem_1", "action": "click", "value": value}
    with (
        caplog.at_level(logging.INFO, logger=registration.__name__),
        patch(
            "browser_service.agent.actions.find_unique_locator_action",
            new=AsyncMock(return_value={**result, "element_id": "elem_1"}),
        ),
        patch("playwright.async_api.async_playwright", new=_fake_playwright()),
        patch.object(registration, "_shipped_element", new=shipped),
        patch.object(registration, "_do_interaction", new=interact),
    ):
        assert register_custom_actions(agent, elements=[step], secrets=SECRETS)
        await agent.tools.registry.execute_action(
            "find_unique_locator",
            {"x": 500, "y": 300, "element_id": "elem_1", "element_description": "d"},
            browser_session=FakeBrowserSession(),
        )
    return [m for m in caplog.messages if "shipped-element" in m], order


async def test_one_line_read_before_the_step_acts(caplog):
    lines, order = await _handled(FOUND, caplog)
    assert lines == [f"   📦 SHIPPED ELEMENT elem_1: {READ_OUT} (signal: shipped-element)"]
    assert order == ["read", "act"]


async def test_no_line_when_nothing_ships(caplog):
    assert await _handled(MISS, caplog) == ([], [])


async def test_no_line_for_a_step_that_types_a_secret(caplog):
    assert await _handled(FOUND, caplog, value="{{KEY}}") == ([], ["act"])


async def test_no_line_for_a_field_that_hides_its_value(caplog):
    assert await _handled(FOUND, caplog, read="") == ([], ["read", "act"])


HTML = f"""
<style>* {{ margin: 0; padding: 0; border: 0; }}
  #save, li {{ display: block; width: 200px; height: 20px; }}</style>
<button id="save">Save   the
  {"x" * 60}</button>
<ul><li>One</li><li>Two</li></ul>
<input id="pw" type="password" value="hunter2">
<input id="plain" type="text" value="typed text">
<div id="field" nlrf-secret contenteditable>{SECRET}<b id="inside">{SECRET}</b></div>
<form id="around">Key <span nlrf-secret>{SECRET}</span></form>
<p id="echo">Your key: {SECRET}</p>
<p id="long">Your key: {LONG}</p>
<p id="hidden" style="display:none">Gone</p>
<iframe id="f" srcdoc="<a id='in'>Inside</a>"></iframe>
"""


@pytest.fixture
async def page():
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page(viewport={"width": 1280, "height": 900})
        await page.set_content(HTML)
        await page.frame_locator("#f").locator("#in").wait_for()
        yield page
        await browser.close()


@pytest.mark.integration
async def test_what_the_line_says_on_a_real_page(page):
    async def said(locator, frame=None):
        return await _shipped_element(page, locator, frame, SECRETS)

    cut = "Save the " + "x" * 31
    assert await said("id=save") == f"<button> id='save' text='{cut}' box=(0, 0, 200, 20)"
    # a collection: its first element
    assert await said("css=li") == "<li> id='' text='One' box=(0, 20, 200, 20)"
    for hides_its_value in ("id=pw", "id=field", "id=inside"):
        assert await said(hides_its_value) == ""
    assert (await said("id=plain")).startswith("<input> id='plain' text='' box=")
    assert (await said("id=around")).startswith("<form> id='around' text='Key' box=")
    assert (await said("id=echo")).startswith("<p> id='echo' text='' box=")
    # the facts cut a text at 80 characters: only the start of this one is there to compare
    assert (await said("id=long")).startswith("<p> id='long' text='' box=")
    assert await said("id=hidden") == "<p> id='hidden' text='Gone' box=none"
    assert (await said('iframe[id="f"] >>> id=in', 'iframe[id="f"]')).startswith(
        "<a> id='in' text='Inside' box="
    )


async def test_a_page_that_cannot_be_read_is_said_and_never_raises():
    assert await _shipped_element(object(), "id=x", None, {}) == "not read (AttributeError)"

"""
The record tier's call site in ``register_custom_actions`` (agent/registration.py) hands the step's
frame to ``apply_record_result``: a result that carries the frame only inside its locator strings
(no ``iframe_context`` key) still gets a read locator with the frame prefix.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from playwright.async_api import async_playwright

from browser_service.agent.registration import register_custom_actions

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

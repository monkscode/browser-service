"""The registered ``find_unique_locator`` on a real Chromium page, for the pick tests (1920x1080).

Real: the finder, every gate, the step's action, the reply. Stand-ins: browser-use's session (its
selector map is built from the page's own elements), its typing / click events (``_events``: a focus,
the keys, then the input, change and blur events of browser-use's ``_trigger_framework_events``), the
CDP connect (it returns the test's page) and the element verifier (scripted verdicts, or none).
"""

import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from playwright.async_api import async_playwright

from browser_service.agent import element_verifier
from browser_service.agent.element_verifier import VerifierOutcome
from browser_service.agent.registration import register_custom_actions
from browser_service.locators.click_target import ELEMENT_DATA_JS

VIEW = (1920, 1080)

_NODE_JS = f"""e => {{
    const data = ({ELEMENT_DATA_JS})(e);
    return {{
        name: e.tagName, xpath: data.xpath, text: data.textContent,
        attributes: Object.fromEntries([...e.attributes].map(a => [a.name, a.value])),
    }};
}}"""

_FRAMEWORK_EVENTS_JS = """e => {
    e.focus();
    e.dispatchEvent(new InputEvent('input', {bubbles: true, cancelable: true, data: e.value}));
    e.dispatchEvent(new Event('change', {bubbles: true, cancelable: true}));
    e.dispatchEvent(new Event('blur', {bubbles: true, cancelable: true}));
}"""


class Node:
    """What bs reads of browser-use's EnhancedDOMTreeNode, taken from a page element (its box is the
    page's, also for an element inside a frame)."""

    parent_node = None

    def __init__(self, handle, read, box):
        self.handle = handle
        self.node_name, self.xpath = read["name"], read["xpath"]
        self.attributes, self.children_nodes = read["attributes"], []
        self.absolute_position = SimpleNamespace(**box)
        self.get_meaningful_text_for_llm = lambda: read["text"]


class _Event:
    def __init__(self, run):
        self._run = run

    def __await__(self):
        return self._run().__await__()

    async def event_result(self, raise_if_any=False, raise_if_none=False):
        return None


class Service:
    """One run of the service on ``page``: ``call`` is one find_unique_locator call of the agent."""

    def __init__(self, page, elements, index=None, verdicts=None, secrets=None):
        self.page, self.elements, self.index = page, elements, index or {}
        self.verdicts, self.secrets = list(verdicts or []), secrets
        self.typed, self.asked = (
            [],
            [],
        )  # the texts of the typing events; the facts the verifier got
        self.agent = SimpleNamespace(tools=None, settings=None)
        verifier = object() if verdicts is not None else None
        assert register_custom_actions(
            self.agent, elements=elements, secrets=secrets, verifier_llm=verifier
        )

    async def _selector_map(self):
        out = {}
        for number, selector in self.index.items():
            handle = await self.find(selector).element_handle()
            box = await handle.bounding_box()
            out[number] = Node(handle, await handle.evaluate(_NODE_JS), box)
        return out

    def find(self, selector):
        """The first match of ``selector``; ``<frame> >>> <selector>`` looks inside the frame."""
        frame, _, inner = selector.rpartition(" >>> ")
        root = self.page.frame_locator(frame) if frame else self.page
        return root.locator(inner).first

    def _events(self, event):
        async def run():
            handle = event.node.handle
            if hasattr(event, "text"):
                self.typed.append(event.text)
                await handle.click()
                await self.page.keyboard.press("Control+A")
                await self.page.keyboard.type(event.text)
                await handle.evaluate(_FRAMEWORK_EVENTS_JS)
            else:
                await handle.click()

        return _Event(run)

    async def _verdict(self, _llm, _query, _step, _action, facts):
        self.asked.append(facts)
        verdict = self.verdicts.pop(0) if self.verdicts else "match"
        return VerifierOutcome(verdict=verdict, reason="scripted" if verdict != "match" else "")

    async def call(self, at, element_id="elem_1", description=None, **params):
        """``at``: a selector (its centre) or a point in page pixels, sent on the 0-1000 grid."""
        if isinstance(at, str):
            box = await self.find(at).bounding_box()
            at = (box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        session = MagicMock(
            spec=[
                "cdp_url",
                "is_cdp_connected",
                "_original_viewport_size",
                "get_selector_map",
                "get_element_by_index",
                "event_bus",
                "logger",
                "agent_focus_target_id",
                "cdp_client",
                "get_current_page_url",
            ]
        )
        session.cdp_url = "ws://127.0.0.1:9222/devtools/browser/0"
        session.cdp_client, session.agent_focus_target_id = None, None
        session.is_cdp_connected, session._original_viewport_size = True, VIEW
        session.logger = logging.getLogger(__name__)
        nodes = await self._selector_map()
        session.get_selector_map = AsyncMock(return_value=nodes)
        session.get_element_by_index = AsyncMock(side_effect=nodes.get)
        session.get_current_page_url = AsyncMock(return_value="https://example.test/")
        session.event_bus = SimpleNamespace(dispatch=self._events)
        browser = SimpleNamespace(contexts=[SimpleNamespace(pages=[self.page])], close=AsyncMock())
        instance = MagicMock(stop=AsyncMock())
        instance.chromium.connect_over_cdp = AsyncMock(return_value=browser)
        starter = SimpleNamespace(start=AsyncMock(return_value=instance))
        spec = next((e for e in self.elements if e["id"] == element_id), {})
        with (
            patch("playwright.async_api.async_playwright", new=lambda: starter),
            patch("browser_use.browser.events.TypeTextEvent", new=SimpleNamespace),
            patch("browser_use.browser.events.ClickElementEvent", new=SimpleNamespace),
            patch.object(element_verifier, "verify_pick", new=self._verdict),
        ):
            return await self.agent.tools.registry.execute_action(
                "find_unique_locator",
                {
                    "x": at[0] / VIEW[0] * 1000,
                    "y": at[1] / VIEW[1] * 1000,
                    "element_id": element_id,
                    "element_description": description or spec.get("description", ""),
                    **params,
                },
                browser_session=session,
            )


@asynccontextmanager
async def open_page(html=None, url=None):
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        try:
            context = await browser.new_context(viewport=dict(zip(("width", "height"), VIEW)))
            page = await context.new_page()
            if url:
                await page.goto(url, wait_until="load")
            if html is not None:
                await page.set_content(html, wait_until="load")
            yield page
        finally:
            await browser.close()


def found(result) -> bool:
    return bool((result.metadata or {}).get("found"))


def shipped(result):
    return (result.metadata or {}).get("best_locator")

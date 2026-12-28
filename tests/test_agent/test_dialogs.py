"""A page's dialog, asked through the action on a real page (dialogs.py).

``test_two_programs_answer`` is the crash itself: two programs on one browser, the other one first. The whole
service with browser-use's own session: test_live_dialogs.py.
"""

import asyncio
import contextlib
import logging
import socket
from types import SimpleNamespace

import pytest
from cdp_use.cdp.registration_library import CDPRegistrationLibrary
from cdp_use.cdp.registry import EventRegistry
from playwright.async_api import async_playwright

from browser_service.agent.dialogs import (
    answer_browser_use,
    answer_playwright,
    answer_to,
    dialog_rule,
)
from tests.test_agent.page_service import Service, found, open_page

PAGE = """<button id=ask onclick="document.getElementById('out').textContent = 'Answer ' + {js}">Ask me</button>
<p id=out>nothing yet</p>"""
ACCEPT_ANN = {"action": "accept", "text": "Ann"}


@pytest.mark.integration
@pytest.mark.parametrize(
    "js, rule, answer",
    [
        ("confirm('Sure?')", None, "true"),
        ("confirm('Sure?')", {"action": "accept"}, "true"),
        ("confirm('Sure?')", {"action": "dismiss"}, "false"),
        ("prompt('Name?', 'Nobody')", None, "null"),
        ("prompt('Name?', 'Nobody')", ACCEPT_ANN, "Ann"),
        ("prompt('Name?', 'Nobody')", {"action": "accept"}, ""),  # Playwright sends no text then
    ],
)
async def test_the_answer_is_the_plans_and_the_next_element_is_found(js, rule, answer):
    mark = {"dialog": rule} if rule else {}
    elements = [
        {"id": "elem_1", "description": "ask button", "action": "click", **mark},
        {"id": "elem_2", "description": "answer", "action": "get_text", **mark},
    ]
    async with open_page(PAGE.replace("{js}", js)) as page:
        service = Service(page, elements, index={1: "#ask"})
        assert found(await service.call("#ask", element_index=1, expected_text="Ask me"))
        assert (await page.locator("#out").text_content()) == f"Answer {answer}"
        kind = js.partition("(")[0]  # told only when the plan says nothing
        assert service.agent._dialogs_without_rule == ({} if rule else {"elem_1": [kind]})
        result = await service.call("#out", "elem_2", expected_text=f"Answer {answer}".strip())
        assert found(result), result.error


@pytest.mark.integration
async def test_an_answer_holds_for_its_own_element_only():
    """The caller marks every element an answer holds for; one alert's answer must not last."""
    dismiss = {"dialog": {"action": "dismiss"}}
    elements = [
        {"id": "elem_1", "description": "ask button", "action": "click", **dismiss},
        {"id": "elem_2", "description": "ask again button", "action": "click"},
    ]
    again = (
        "<button id=again onclick=\"this.textContent = 'Again ' + confirm('Sure?')\">Again</button>"
    )
    async with open_page(PAGE.replace("{js}", "confirm('Sure?')") + again) as page:
        service = Service(page, elements, index={1: "#ask", 2: "#again"})
        assert found(await service.call("#ask", element_index=1, expected_text="Ask me"))
        assert await page.locator("#out").text_content() == "Answer false"
        result = await service.call("#again", "elem_2", element_index=2, expected_text="Again")
        assert found(result), result.error
        assert await page.locator("#again").text_content() == "Again true"
        assert service.agent._dialogs_without_rule == {"elem_2": ["confirm"]}


@pytest.mark.integration
async def test_two_programs_answer():
    """Red without ``answer_playwright``: Playwright's process ends at the first dialog, or the page gets "false"."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    async def accept(dialog):
        with contextlib.suppress(Exception):
            await dialog.accept()

    async with async_playwright() as first, async_playwright() as second:
        browser = await first.chromium.launch(args=[f"--remote-debugging-port={port}"])
        try:
            other = (await first.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")).contexts[0]
            other.on("dialog", accept)
            theirs = await other.new_page()
            await theirs.set_content(PAGE.replace("{js}", "confirm('Sure?')"))
            connected = await second.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
            (ours,) = [p for p in connected.contexts[0].pages if await p.locator("#ask").count()]
            answer_playwright(ours, lambda kind: (True, ""), str)
            for _ in range(5):
                await theirs.click("#ask")
                assert await ours.locator("#out").inner_text() == "Answer true"
                await ours.evaluate("document.getElementById('out').textContent = ''")
        finally:
            await browser.close()


@pytest.mark.parametrize(
    "given, rule",
    [
        ({"action": "accept"}, (True, "")),
        ({"action": "dismiss", "text": "x"}, (False, "x")),
        ({"action": "accept", "text": "Ann"}, (True, "Ann")),
        ({"action": "accept", "text": 7}, (True, "")),
        ({"action": "ignore"}, None),
        ({}, None),
        ("accept", None),
        (None, None),
    ],
)
def test_the_mark_of_an_element(given, rule):
    assert dialog_rule({"id": "elem_1", "dialog": given}) == rule
    assert dialog_rule({"id": "elem_1"}) is None


def test_without_a_rule_only_a_prompt_is_dismissed():
    kinds = ("alert", "confirm", "beforeunload", "prompt")
    assert [answer_to(kind, None)[0] for kind in kinds] == [True, True, True, False]
    assert [answer_to(kind, (False, "")) for kind in kinds] == [(False, "")] * 4


async def test_browser_use_no_longer_answers_by_itself(caplog):
    """Its handler is registered again for every new tab: ours stays. Other events keep theirs."""
    caplog.set_level(logging.INFO)
    registry, sent, refused = EventRegistry(), [], []

    async def handle(params, session_id):
        if sent:
            refused.append(session_id)
            raise RuntimeError("No dialog is showing")
        sent.append((params, session_id))

    client = SimpleNamespace(
        _event_registry=registry,
        send=SimpleNamespace(Page=SimpleNamespace(handleJavaScriptDialog=handle)),
    )
    session = SimpleNamespace(_cdp_client_root=client, _closed_popup_messages=[])
    answer_browser_use(
        session, lambda kind: (True, "my word"), lambda m: "" if "secret" in m else m
    )
    theirs, heard = CDPRegistrationLibrary(registry), []
    theirs.Page.javascriptDialogOpening(lambda *_: heard.append("dialog"))
    theirs.Page.loadEventFired(lambda *_: heard.append("load"))

    # one dialog, told to both sessions browser-use holds on the tab
    event = {"type": "prompt", "message": "a secret"}
    for session_id in ("s1", "s2"):
        await registry.handle_event("Page.javascriptDialogOpening", event, session_id)
    await registry.handle_event("Page.loadEventFired", {}, "s1")
    assert not sent  # the loop that reads the browser's replies was not held
    await asyncio.sleep(0)

    assert sent == [({"accept": True, "promptText": "my word"}, "s1")] and refused == ["s2"]
    assert heard == ["load"] and session._closed_popup_messages == []
    (line,) = [r.getMessage() for r in caplog.records if "dialog-answered" in r.getMessage()]
    assert "secret" not in line and "my word" not in line

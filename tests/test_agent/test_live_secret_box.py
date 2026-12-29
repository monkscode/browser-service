"""A secret typed into an editor stays out of our log and the result when the agent then points at the box
around the editor, and out of the page list the model reads: browser-use's real nodes, a local page.

    pytest tests/test_agent/test_live_secret_box.py -m live
"""

import json
import logging

import pytest

from browser_service.agent.page_list import show_the_whole_page
from tests.test_agent.test_live_new_tab import PAGES, shop

pytestmark = [pytest.mark.integration, pytest.mark.live]

V, PIN = "Zq131-made-up-7", "48217"
EDITOR = '<div id="ed" contenteditable aria-label="Key text" style="height:30px"></div>'
BOXES = {
    "div": f'<div id="box" onclick="1" style="padding-bottom:200px">Key {EDITOR}</div>',
    "combobox": f'<div id="box" role="combobox" tabindex="0" style="padding-bottom:200px">Key {EDITOR}</div>',
}


@pytest.mark.parametrize("by_point", [False, True], ids=["number", "point"])
@pytest.mark.parametrize("value, shown", [("{{KEY}}", False), (V, True)], ids=["secret", "plain"])
@pytest.mark.parametrize("box", BOXES)
async def test_the_box_around_a_typed_secret(box, value, shown, by_point, monkeypatch, caplog):
    """The plain value is the known positive: the same reads show it. Only our own log lines are looked at:
    browser-use itself writes a clicked element's text at DEBUG."""
    monkeypatch.setitem(PAGES, "/", f"<title>Keys</title>{BOXES[box]}<p>End</p>")
    steps = ("input", "the key editor", value), ("click", "the box around the key", "")
    async with shop(*steps, secrets={"KEY": V}) as run:
        typed = await run.find("elem_1", "ed", "Key text")
        assert typed.metadata["found"], typed.error
        caplog.clear()
        caplog.set_level(logging.DEBUG, logger="browser_service")
        result = await run.find("elem_2", "box", by_point=by_point)
        nodes = (await run.session.get_selector_map()).values()
        (around,) = (n for n in nodes if n.attributes.get("id") == "box")
        assert V in around.get_all_children_text()  # it is really there
    log = "\n".join(r.getMessage() for r in caplog.records if r.name.startswith("browser_service"))
    reply = f"{result.extracted_content} {result.error} {result.long_term_memory}"
    assert (V in log + json.dumps(result.metadata, default=str)) is shown, log
    assert V not in reply


FIELD = 'id="ed" aria-label="Key text"'
COPIES = "this.setAttribute('value', this.value)"  # as React does
NOW = "this.setAttribute('aria-valuenow', this.value)"
FIELDS = {
    "editor": EDITOR,
    "number": f'<input type="number" {FIELD}>',
    "spinbutton": f'<input role="spinbutton" {FIELD} oninput="{COPIES}; {NOW}">',
    "text-field-that-copies": f'<input {FIELD} oninput="{COPIES}">',
    "password-made-readable": f'<input type="password" {FIELD} oninput="{COPIES}; this.type = \'text\'">',
}


@pytest.mark.parametrize("secret", [True, False], ids=["secret", "plain"])
@pytest.mark.parametrize("field", FIELDS)
async def test_the_list_the_model_reads_after_typing(field, secret, monkeypatch):
    """The plain value is the known positive: the same list shows it."""
    assert show_the_whole_page()
    monkeypatch.setitem(PAGES, "/", f"<title>Keys</title>{FIELDS[field]}<p>End</p>")
    typed_text = PIN if field in ("number", "spinbutton") else V
    value = "{{KEY}}" if secret else typed_text
    async with shop(("input", "the key editor", value), secrets={"KEY": typed_text}) as run:
        typed = await run.find("elem_1", "ed", "Key text")
        assert typed.metadata["found"], typed.error
        state = await run.session.get_browser_state_summary()
        page_list = state.dom_state.llm_representation()
    assert (typed_text in page_list) is not secret, page_list
    assert "Key text" in page_list and "End" in page_list  # the field and the rest of the page stay


@pytest.mark.parametrize("value, shown", [("{{KEY}}", False), (V, True)], ids=["secret", "plain"])
@pytest.mark.parametrize("clicked", ["ed", "box"])
async def test_the_answer_to_the_models_own_click(clicked, value, shown, monkeypatch):
    """browser-use's click action answers with the text of what was clicked."""
    from browser_use.tools import service

    assert show_the_whole_page()
    monkeypatch.setitem(PAGES, "/", f"<title>Keys</title>{BOXES['div']}<p>End</p>")
    async with shop(("input", "the key editor", value), secrets={"KEY": V}) as run:
        assert (await run.find("elem_1", "ed", "Key text")).metadata["found"]
        await run.session.get_browser_state_summary()
        nodes = (await run.session.get_selector_map()).values()
        (node,) = (n for n in nodes if n.attributes.get("id") == clicked)
        answer = service.get_click_description(node)
    assert ("Zq131" in answer) is shown, answer
    assert "div" in answer

"""A box around a field that got a secret gives the secret to no log line and no result (s1226-2).

The field itself: test_hidden_value.py, test_hidden_value_page.py. browser-use's real nodes:
tests/test_agent/test_live_secret_box.py. Made-up value only.
"""

import json
import logging
from unittest.mock import MagicMock

import pytest

from browser_service.agent.actions import _read_resolved_element
from browser_service.agent.record_tier import OPENER_JS
from browser_service.agent.registration import _dom_node_text
from browser_service.locators.click_target import ELEMENT_DATA_JS
from browser_service.locators.handlers.dropdown import _discover_label_from_dom
from browser_service.locators.hidden_value import SECRET_MARK, holds_secret
from browser_service.locators.read_target import resolve_read_address
from tests.test_locators.live_ship import NUMBER, POINT, ship
from tests.test_locators.test_hidden_value import Node
from tests.test_locators.test_hidden_value_page import P_XPATH_JS, V, _on_page


def _around(*children, attributes=None, text=f"Key {V}"):
    node = Node(attributes or {}, children_text=text)
    node.node_name, node.children_nodes = "DIV", list(children)
    return node


def _editor(name="DIV"):
    node = Node({SECRET_MARK: ""}, children_text=V)
    node.node_name = name
    return node


def test_a_box_at_any_depth_shows_its_label_only():
    assert _dom_node_text(_around(_editor())) == ""
    assert _dom_node_text(_around(_around(_around(), _around(_editor())))) == ""
    assert _dom_node_text(_around(_editor("TEXTAREA"), attributes={"aria-label": "Key"})) == "Key"


def test_a_box_without_a_typed_text_in_it_is_read_as_before():
    assert _dom_node_text(_around(_around())) == f"Key {V}"
    # an <input> shows nothing in the text of its box, marked or not
    assert _dom_node_text(_around(_editor("INPUT"), text="Password")) == "Password"


def test_only_what_the_text_function_walks_counts():
    """browser-use's text function enters no shadow root and no frame; a mock's children never end."""
    node = _around(text="Key")
    node.shadow_roots, node.content_document = [_around(_editor())], _around(_editor())
    assert not holds_secret(node)
    assert not holds_secret(MagicMock())


BOX = (
    '<div id="f" onclick="1" style="padding-bottom:99px">Key <div contenteditable%s>'
    + V
    + "</div></div>"
)
BOXES = [(BOX % " nlrf-secret", False), (BOX % "", True)]


async def _box_reads(html, caplog):
    caplog.set_level(logging.DEBUG)

    async def run(page):
        box = page.locator("#f")
        xpath = {"xpath": await box.evaluate(P_XPATH_JS)}
        return {
            "data": await box.evaluate(ELEMENT_DATA_JS),
            "resolved": await _read_resolved_element(page, "#f"),
            "address": await resolve_read_address(page, "Account", xpath, None),
        }

    return await _on_page(html, run)


@pytest.mark.parametrize("read", ["data", "resolved", "address"])
@pytest.mark.parametrize("html, shown", BOXES, ids=["marked", "unmarked"])
@pytest.mark.integration
@pytest.mark.fixture
async def test_no_reader_of_a_box_gives_the_secret(html, shown, read, caplog):
    said = json.dumps((await _box_reads(html, caplog))[read]).casefold()
    assert (V.casefold() in said) is shown
    if not shown:
        assert V.casefold() not in caplog.text.casefold()


WAYS = {
    "the agent's own locator": (BOX, "#f", {"by": POINT, "candidate_locator": "id=f"}),
    "the control in a bare box": (
        f"<p><a href=/x>Key <b%s>{V}</b></a></p>",
        "p",
        {"by": NUMBER, "words": "Key"},
    ),
}


@pytest.mark.parametrize("mark, shown", [(" nlrf-secret", False), ("", True)])
@pytest.mark.parametrize("way", WAYS)
@pytest.mark.integration
@pytest.mark.fixture
async def test_the_finder_gives_no_secret_of_a_box(way, mark, shown, caplog):
    caplog.set_level(logging.DEBUG)
    html, at, call = WAYS[way]
    result, same = await ship(html % mark, at, **call)
    assert same, result
    assert (V in caplog.text + json.dumps(result, default=str)) is shown


LABELLED = f"<p id=l>Key <b nlrf-secret>{V}</b></p><input id=f aria-labelledby=l>"
SEARCHES = {
    "a point alone": (BOX % " nlrf-secret", {"by": POINT}),
    "a point with other words": (BOX % " nlrf-secret", {"by": POINT, "words": "Account"}),
    "a field its name lies beside": (LABELLED, {"by": NUMBER, "words": "Account"}),
    "its own locator, other words": (
        BOX % " nlrf-secret",
        {"by": POINT, "words": "Account", "candidate_locator": "id=f"},
    ),
}


@pytest.mark.parametrize("way", SEARCHES)
@pytest.mark.integration
@pytest.mark.fixture
async def test_a_search_that_reads_the_box_logs_no_secret(way, caplog):
    caplog.set_level(logging.DEBUG)
    html, call = SEARCHES[way]
    result, _ = await ship(html, "#f", **call)
    assert V.casefold() not in (caplog.text + json.dumps(result, default=str)).casefold()


@pytest.mark.integration
@pytest.mark.fixture
async def test_a_box_around_a_marked_input_keeps_its_text(caplog):
    html = f'<label id="f">Password <input nlrf-secret value="{V}"></label>'
    out = await _box_reads(html, caplog)
    assert out["data"]["textContent"] == out["resolved"]["textContent"] == "Password"
    assert "'password'" in out["address"]["unconfirmed"]
    assert V not in json.dumps(out) + caplog.text


LABEL = "<label for=s id=l>Key <span contenteditable%s>" + V + "</span></label>"
SELECT = "<select id=s><option>a</select><div id=o role=combobox aria-labelledby=l>a</div>"


@pytest.mark.parametrize("mark, shown", [(" nlrf-secret", False), ("", True)])
@pytest.mark.parametrize("label", [LABEL, LABEL.replace(" for=s", "")], ids=["for", "beside"])
@pytest.mark.integration
@pytest.mark.fixture
async def test_a_label_around_a_secret_names_no_dropdown(label, mark, shown):
    async def run(page):
        xpath = {"xpath": "/" + await page.locator("#s").evaluate(P_XPATH_JS)}
        opener = page.locator("#o")
        by_label_for = (
            f"e => {{ e.removeAttribute('aria-labelledby'); e.id = 's'; return ({OPENER_JS})(e); }}"
        )
        return [
            await _discover_label_from_dom(xpath, page, "s"),
            await _discover_label_from_dom(xpath, page, None),
            (await opener.evaluate(OPENER_JS))["name"],
            (await opener.evaluate(by_label_for))["name"] if "for=" in label else V,
        ]

    names = await _on_page(f"<form>{label % mark}{SELECT}</form>", run)
    if "for=" not in label:
        names.pop()
    assert [V in (name or "") for name in names] == [shown] * len(names), names

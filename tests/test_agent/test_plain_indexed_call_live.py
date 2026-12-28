"""A plain call (a valid index, the point on that element, its text) stays as it was (plan 2026-12-23,
E1 + E2), through the registered action and the full cascade on real Chromium.

The values below were written down from commit 2bc6fbd, before E1 and E2: what the finder is asked, what
ships and what the agent is answered. Only the memory line grew: its old text, then E1's done / next.

    pytest tests/test_agent/test_plain_indexed_call_live.py -m fixture
"""

import functools
from unittest.mock import patch

import pytest

from browser_service.agent import actions
from tests.test_agent.page_service import Service, open_page

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

PAGE = """<style>*{margin:0} body{padding:20px} button,input,p{display:block;margin:10px;height:40px;
width:200px}</style>
<h1>Shop</h1><input id="q" name="q" placeholder="Search"><button class="go">Buy now</button>
<button class="stop">Cancel</button><p class="total">Total 12.00</p><input id="mail" name="mail">"""
INDEX = {5: "#q", 6: "button.go", 7: "button.stop", 8: "p.total", 9: "#mail"}
ELEMENTS = [
    {"id": "elem_1", "action": "input", "value": "shoes", "description": "the search field"},
    {"id": "elem_2", "action": "click", "description": "the Buy now button"},
    {"id": "elem_3", "action": "get_text", "description": "the total line"},
    {"id": "elem_4", "action": "input", "value": "a@b.c", "description": "the mail field"},
]
ASKED = {
    "candidate_locator": None,
    "group_mark": None,
    "iframe_context": None,
    "is_collection": False,
    "locate_only": False,
    "pixel_point": None,
    "pointed_by_index": True,
    "row_anchor_text": None,
    "row_box_picks": (),
    "sent_flag": None,
    "vision_framework_hint": None,
    "vision_type_hint": None,
}
KEYS = set(
    "all_locators approach_metrics best_locator coordinates count description element_id element_info "
    "element_type found interaction_status semantic_match stability tab unique valid validated "
    "validation_method validation_summary".split()
)
READ_KEYS = KEYS | {"read_address_source", "read_target_rewritten_from"}
# element -> its index and selector, the text sent; the centre of its box, its xpath, the locator that
# shipped, the result's keys, the line about the action, the memory line
CALLS = {
    "elem_1": (
        (5, "Search"),
        ((130, 87), "html[1]/body[1]/input[1]", "#q", KEYS),
        "✅ AUTO-ACTION COMPLETE: Typed 'shoes' (fill, verified)\n",
        "elem_1 ✅ input performed · validated = #q",
    ),
    "elem_2": (
        (6, "Buy now"),
        ((130, 137), "html[1]/body[1]/button[1]", 'text="Buy now"', KEYS),
        "✅ AUTO-ACTION COMPLETE: Clicked element\n",
        'elem_2 ✅ click performed · validated = text="Buy now"',
    ),
    "elem_3": (
        (8, "Total 12.00"),
        ((130, 237), "html[1]/body[1]/p[1]", "p.total", READ_KEYS),
        "",
        "elem_3 validated = p.total",
    ),
}


@pytest.mark.parametrize("empty", [{}, {"then": [], "shows": ""}], ids=["older-caller", "empty"])
async def test_what_is_asked_shipped_and_answered(empty):
    """A plan without Task C's fields, or with nothing in them, is answered word for word as before."""
    asked, real = [], actions.find_unique_locator_action

    @functools.wraps(real)
    async def spy(**kwargs):
        asked.append({k: v for k, v in kwargs.items() if k not in ("page", "browser_session")})
        return await real(**kwargs)

    async with open_page(PAGE) as page:
        with patch.object(actions, "find_unique_locator_action", new=spy):
            elements = [{**spec, **empty} for spec in ELEMENTS]
            service = Service(page, elements, index=INDEX)  # the registration binds the finder
            for number, spec in enumerate(ELEMENTS[:3], start=2):
                sent, (centre, xpath, locator, keys), acted, memory = CALLS[spec["id"]]
                result = await service.call(
                    INDEX[sent[0]],
                    element_id=spec["id"],
                    element_index=sent[0],
                    expected_text=sent[1],
                )
                (call,) = asked  # one search a call
                asked.clear()
                assert call.pop("element_data")["xpath"] == xpath
                assert call == {
                    **ASKED,
                    "x": centre[0],
                    "y": centre[1],
                    "vision_point": centre,
                    "agent_point": centre,
                    "element_id": spec["id"],
                    "element_description": spec["description"],
                    "step_description": spec["description"],
                    "expected_text": sent[1],
                    "action": spec["action"],
                }
                assert set(result.metadata) == keys
                assert result.metadata["best_locator"] == locator
                assert [e["locator"] for e in result.metadata["all_locators"]] == [locator]
                assert result.extracted_content == (
                    f"✅ LOCATOR VALIDATED BY PLAYWRIGHT\nElement: {spec['id']}\nLocator: {locator}\n"
                    f"{acted}Proceed to the next element."
                )
                assert result.long_term_memory == f"{memory} · DONE · next: elem_{number}"
                assert result.error is None and not result.is_done

"""The page's own words of the option a select step picked (runs a4c575c9 and 4f81fa75: the plan says "75%" and "Release
Group", the options read "Set to 75%" and "Release group"; the pick was loose, the test then asked for the plan's words
as an exact label and stopped after 30 s).

browser-use's select event is played by the script it sends (text or value, any letter case); the rest is real.

    pytest tests/test_agent/test_picked_option_live.py -m integration
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tests.test_agent.page_service import Service, _Event, found, open_page

pytestmark = pytest.mark.integration

METER = "".join(f"<option value='{n}%'>Set to {n}%</option>" for n in (25, 50, 75, 100))
TYPES = "<option value=artist>Artist</option><option value=group>Release group</option><option value=release>Release</option>"

_SELECT_JS = """(select, text) => {
    const wanted = text.toLowerCase();
    const option = [...select.options].find((o) => o.text.trim().toLowerCase() === wanted || o.value.toLowerCase() === wanted);
    if (!option) return {success: 'false'};
    option.selected = true;
    select.dispatchEvent(new Event('change', {bubbles: true}));
    return {success: 'true'};
}"""


class Selecting(Service):
    def _events(self, event):
        class Sent(_Event):
            async def event_result(self, raise_if_any=False, raise_if_none=False):
                return await event.node.handle.evaluate(_SELECT_JS, event.text)

        async def run():
            return None

        return Sent(run)


async def _pick(html, value, secrets=None, at="select", index=5):
    async with open_page(f"<label>Type {html}</label>") as page:
        step = {"id": "elem_1", "action": "select", "description": "type dropdown", "value": value}
        service = Selecting(page, [step], index={5: at}, secrets=secrets)
        with patch("browser_use.browser.events.SelectDropdownOptionEvent", new=SimpleNamespace):
            result = await service.call(at, **({"element_index": index} if index else {}))
        assert found(result)
        return result.metadata


@pytest.mark.parametrize("index", [5, None], ids=["by-number", "by-point"])
@pytest.mark.parametrize(
    "options, value, label",
    [
        (METER, "75%", "Set to 75%"),
        (METER, "label    75%", "Set to 75%"),
        (METER, "Set to 75%", None),
        (TYPES, "Release group", None),
        (TYPES, "Artist", None),
    ],
    ids=["by-its-value", "with-a-prefix", "the-label", "the-label-again", "one-word"],
)
async def test_the_words_of_the_picked_option(options, value, label, index):
    answer = await _pick(f"<select id=kind>{options}</select>", value, index=index)
    assert answer["interaction_status"] == "auto_ok"
    assert answer.get("option_label") == label


async def test_an_option_drawn_further_in_keeps_its_blanks():
    """The test picks by the exact label, "Shoes" alone is none."""
    html = "<select id=kind><option>Clothes</option><option>&nbsp;&nbsp;Shoes</option></select>"
    assert (await _pick(html, "Shoes"))["option_label"] == "\u00a0\u00a0Shoes"


async def test_another_letter_case():
    answer = await _pick(f"<select id=kind>{TYPES}</select>", "Release Group")
    assert answer["option_label"] == "Release group"


async def test_a_label_attribute_is_what_the_test_selects_by():
    html = "<select id=kind><option>Any</option><option value=us label='United States'>USA</option></select>"
    assert (await _pick(html, "us"))["option_label"] == "United States"


@pytest.mark.parametrize(
    "html, value",
    [
        # two options fit: which one is meant is not ours to say
        ("<select id=k><option value=x>RED</option><option value=y>Red</option></select>", "red"),
        (
            "<select id=k><option value=red>Dark</option><option value=y>Red</option></select>",
            "red",
        ),
        # the label names two options
        ("<select id=k><option value=a>Same</option><option value=b>Same</option></select>", "b"),
        # the page went back to another option
        (
            "<select id=k onchange='this.selectedIndex = 0'><option>Any</option><option value=b>Blue</option></select>",
            "b",
        ),
        # a field the page keeps to itself
        (
            "<div nlrf-secret><select id=k><option>Any</option><option value=b>Blue</option></select></div>",
            "b",
        ),
        # the page is left
        (
            "<select id=k onchange='document.body.innerHTML = \"<p>Done</p>\"'><option>Any</option>"
            "<option value=b>Blue</option></select>",
            "b",
        ),
        (
            "<select id=k multiple><option selected>Any</option><option>Blue</option></select>",
            "Red",
        ),
    ],
    ids=[
        "two-texts",
        "text-and-value",
        "one-label-twice",
        "reverted",
        "secret-field",
        "page-left",
        "no-such",
    ],
)
async def test_not_sure_is_not_told(html, value):
    assert "option_label" not in await _pick(html, value)


async def test_a_secret_is_never_told():
    html = (
        "<select id=k><option>Any</option><option value=blue-moon-9>Blue Moon 9</option></select>"
    )
    answer = await _pick(html, "{{COLOUR}}", secrets={"COLOUR": "blue-moon-9"})
    assert "option_label" not in answer
    # a label that shows a stored secret
    html = "<select id=k><option>Any</option><option value=b>Key blue-moon-9</option></select>"
    assert "option_label" not in await _pick(html, "b", secrets={"COLOUR": "blue-moon-9"})


async def test_the_select_behind_a_tom_select():
    html = (
        "<select id=k style=display:none><option value=''>Any</option><option value=in>India</option></select>"
        "<div class='ts-wrapper single'><div class=ts-control><input id=k-ts-control placeholder=Country></div></div>"
        "<script>k.tomselect = {setValue: (v) => { k.value = v }}</script>"
    )
    answer = await _pick(html, "india", at="#k-ts-control")
    if answer.get("dropdown_framework") == "tom-select":
        assert answer["option_label"] == "India"
    else:
        pytest.fail(f"not a Tom Select to the finder: {answer.get('dropdown_framework')!r}")


def _sort(*labels):
    return (
        "<select id=k>"
        + "".join(f"<option value=v{i}>{t}</option>" for i, t in enumerate(labels))
        + "</select>"
    )


ORDERS = ("Default sorting", "Sort by price: low to high", "Sort by price: high to low")


@pytest.mark.parametrize("index", [5, None], ids=["by-number", "by-point"])
@pytest.mark.parametrize(
    "labels, value, label",
    [
        (ORDERS, "price: low to high", ORDERS[1]),
        (ORDERS, "Price:  High to Low", ORDERS[2]),
        (("Größe (EU 41) lang", "Größe (EU 42) lang"), "größe (eu 42)", "Größe (EU 42) lang"),
        (("5 items per page", "10 items per page"), "10 items", "10 items per page"),
        # a whole label wins, whoever else holds it
        (("Extra dark red", "Dark red"), "dark red", "Dark red"),
        (("Any", "Extra large", "Large"), "large", "Large"),
    ],
    ids=["its-part", "other-case-and-spaces", "signs", "per-page", "whole-first", "one-whole-word"],
)
async def test_the_one_option_that_holds_the_words(labels, value, label, index):
    """Run 969c494b: the plan's words are a part of the page's label."""
    answer = await _pick(_sort(*labels), value, index=index)
    assert (answer["interaction_status"], answer["option_label"]) == ("auto_ok", label)


@pytest.mark.parametrize(
    "labels, value",
    [
        (("Any", "Very dark red", "Dark red wine"), "dark red"),
        (("Any", "Dark red"), "Red"),
        (("Any", "Size 100 cm"), "size 10"),
        (("Any", "Unpaid orders"), "paid orders"),
        (ORDERS, "price: newest first"),
        (("Any", "Not in stock"), "in stock"),
        (("Choose", "West New York", "Boston"), "New York"),
        (("2 to 5 years", "12 to 15 years"), "5 years"),
        (("Set to 1 kg", "</option><option value=off disabled>Set to 2 kg"), "2 kg"),
    ],
    ids=[
        "two-hold-them",
        "one-word",
        "cut-number",
        "cut-word",
        "nobody",
        "its-opposite",
        "another-town",
        "a-range",
        "off",
    ],
)
async def test_a_part_that_is_not_sure_picks_nothing(labels, value):
    async with open_page(f"<label>Type {_sort(*labels)}</label>") as page:
        step = {"id": "elem_1", "action": "select", "description": "type", "value": value}
        service = Selecting(page, [step], index={5: "select"})
        with patch("browser_use.browser.events.SelectDropdownOptionEvent", new=SimpleNamespace):
            result = await service.call("select", element_index=5)
        assert result.metadata["interaction_status"] == "auto_failed"
        assert "option_label" not in result.metadata
        assert await page.locator("select").input_value() == "v0"


async def test_a_stored_secret_is_never_matched_by_its_part():
    html = _sort("Any", "My blue moon 9 plan")
    answer = await _pick(html, "{{PLAN}}", secrets={"PLAN": "blue moon 9"})
    assert answer["interaction_status"] == "auto_failed" and "option_label" not in answer

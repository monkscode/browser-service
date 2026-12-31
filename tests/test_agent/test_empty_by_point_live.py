"""An empty display is read by its point (plan 2026-12-23, A5), through the registered action on real Chromium.

Weekly d21: a calculator's empty screen shows no number and no text, so the agent has nothing to send but
the point; it guessed an id that names nothing, or sent none, and the read was refused as "no evidence".
Now the element under the point is taken when it is one empty, visible display; its address comes from
the page, and it ships only on the element checker's "match". One "mismatch" is the last word on it.

    pytest tests/test_agent/test_empty_by_point_live.py -m fixture
"""

import logging
from pathlib import Path

import pytest

from browser_service.locators.pointed_identity import empty_point_address
from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

HTML = (
    Path(__file__).resolve().parents[1]
    / "test_locators"
    / "locator_fixtures"
    / "empty_display_calculator.html"
).read_text(encoding="utf-8")
SCREEN = {"id": "elem_1", "action": "get_text", "description": "calculator display"}


def _service(page, verdicts=("match",), **step):
    return Service(page, [{**SCREEN, **step}], verdicts=None if verdicts is None else verdicts)


@pytest.mark.parametrize(
    "candidate", [None, "", "id=screen", "css=output.display"], ids=["none", "blank", "id", "css"]
)
@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"expected_text": "  "},
        {"element_index": 0},
        {"element_index": 99},
        {"is_collection": False},
    ],
    ids=["plain", "blank-text", "index-0", "index-gone", "flag-false"],
)
async def test_the_empty_screen_ships_by_its_point_on_a_match(candidate, extra, caplog):
    async with open_page(HTML) as page:
        service = _service(page)
        with caplog.at_level(logging.INFO):
            result = await service.call(".screen", candidate_locator=candidate, **extra)
        assert found(result), result
        assert await page.locator(shipped(result)).get_attribute("class") == "screen"
        assert await page.locator(shipped(result)).count() == 1
    assert "signal: no-evidence-empty-point" in caplog.text
    (told,) = service.asked
    assert (told["class"], told["own_text"]) == ("screen", "(empty)")
    assert "item_text" not in told
    assert "item_position" not in told


async def test_the_checker_is_not_told_the_text_of_the_whole_item():
    """Six of twelve answers on the RIGHT display were "mismatch": item_text lists all the buttons."""
    keys = "".join(f"<span>{n}</span>" for n in range(10))
    html = f"<ul><li><div class=screen style='height:40px'></div>{keys}</li></ul>"
    async with open_page(html) as page:
        for candidate in (None, "div.screen"):
            service = _service(page)
            assert found(await service.call(".screen", candidate_locator=candidate))
            assert set(service.asked[0]) & {"item_text", "item_position"} == set()


@pytest.mark.parametrize("candidate", [".said", ".dup", ".keys", ".sr", "div[", "text='7'", "div"])
async def test_a_candidate_that_names_something_else_is_refused(candidate):
    """Only a candidate that matches nothing counts as none."""
    async with open_page(HTML) as page:
        service = _service(page)
        result = await service.call(".screen", candidate_locator=candidate)
        assert not found(result)
        assert service.asked == []


@pytest.mark.parametrize(
    "at",
    [
        ".said",
        ".btn",
        ".field",
        ".pic",
        ".tiny",
        ".clear",
        ".hidden",
        ".cr-clip-path",
        ".cr-slider",
        ".covered",
        ".pe-none",
        ".sr",
        (1800, 1000),
        (5, 1079),
    ],
)
async def test_what_is_no_empty_display_is_refused_and_not_asked(at):
    async with open_page(HTML) as page:
        service = _service(page)
        result = await service.call(at)
        assert not found(result)
        assert service.asked == []


async def test_a_visible_announcer_under_the_point_still_needs_the_match():
    """bs #72's announcer is 1x1 and clipped: never a display, also with the point on its box."""
    html = (
        "<div class=sr role=alert style='position:absolute;left:100px;top:100px;width:1px;height:1px;"
        "overflow:hidden;clip:rect(0 0 0 0)'></div>"
    )
    async with open_page(html) as page:
        service = _service(page)
        assert not found(await service.call((100, 100)))
        assert service.asked == []


@pytest.mark.parametrize("verdict", ["mismatch", "unsure", "skipped"])
async def test_only_a_match_ships(verdict):
    async with open_page(HTML) as page:
        service = _service(page, [verdict, verdict])
        assert not found(await service.call(".screen"))
        assert service.asked


async def test_without_the_checker_nothing_ships():
    async with open_page(HTML) as page:
        service = _service(page, None)
        assert not found(await service.call(".screen"))


@pytest.mark.parametrize("again", [None, "css=.calc > .screen", "id=screen"])
async def test_one_mismatch_on_an_element_is_final(again, caplog):
    """By the point or by any locator: it is not asked again until it says match."""
    async with open_page(HTML) as page:
        service = _service(page, ["mismatch", "match"])
        first = await service.call(".screen")
        with caplog.at_level(logging.INFO):
            second = await service.call(".screen", candidate_locator=again)
        assert (found(first), found(second)) == (False, False)
        assert len(service.asked) == 1
        assert "NOT FOUND" in second.extracted_content
    assert "judged this element a different one before" in caplog.text


async def test_a_mismatch_says_nothing_about_another_empty_element():
    html = "<div class=a style='height:40px'></div><div class=b style='height:40px'></div>"
    async with open_page(html) as page:
        service = _service(page, ["mismatch", "match"])
        assert not found(await service.call(".a"))
        result = await service.call(".b")
        assert shipped(result) == "div.b"


@pytest.mark.parametrize(
    "step, params",
    [
        ({"action": "click"}, {}),
        ({"action": "input", "value": "5"}, {}),
        ({"locate_only": True}, {"candidate_locator": "id=screen"}),
        ({}, {"is_collection": True}),
        ({"group": True}, {}),
    ],
    ids=["click", "input", "locate-only", "collection", "group"],
)
async def test_only_the_read_of_one_value_takes_the_point(step, params, caplog):
    async with open_page(HTML) as page:
        with caplog.at_level(logging.INFO):
            await _service(page, **step).call(".screen", **params)
    assert "no-evidence-empty-point" not in caplog.text


async def test_inside_a_frame_the_call_stays_refused():
    """The point names the <iframe> box there, which bs #72 refuses as evidence: as before this item."""
    async with open_page("<iframe id=f width=900 height=700></iframe>") as page:
        await page.locator("#f").evaluate("(f, html) => { f.srcdoc = html; }", HTML)
        await page.frame_locator("#f").locator(".screen").wait_for(state="attached")
        service = Service(page, [SCREEN], index={1: "iframe"}, verdicts=["match"])
        assert not found(await service.call("iframe >>> .screen"))
        assert service.asked == []
        box = await page.frame_locator("#f").locator(".screen").bounding_box()
        point = (box["x"] + 20, box["y"] + 20)
        frame = 'iframe[id="f"]'
        address = await empty_point_address(page, frame, None, point)  # the rule itself reads it
        assert await page.frame_locator(frame).locator(address).get_attribute("class") == "screen"


async def test_an_open_shadow_root_is_refused():
    html = (
        "<x-calc></x-calc><script>document.querySelector('x-calc').attachShadow({mode: 'open'})"
        ".innerHTML = '<div class=screen style=\"width:200px;height:40px\"></div>';</script>"
    )
    async with open_page(html) as page:
        service = _service(page)
        assert not found(await service.call((60, 30)))
        assert service.asked == []


async def test_a_display_that_fills_before_the_call_is_refused():
    async with open_page(HTML) as page:
        await page.locator(".screen").evaluate("e => { e.textContent = '5'; }")
        service = _service(page)
        assert not found(await service.call(".screen"))
        assert service.asked == []


# Run dcfcdd71: a drawn meter, the words "(75%)" stand in the label beside it.
METER = (
    "<table><tr><td><label id=said>HTML Meter: (75%)</label></td>"
    "<td><meter id=bar value=0.75 style='width:200px;height:20px'></meter></td></tr></table>"
)
READ = {"id": "elem_1", "action": "get_text", "description": "meter showing the progress"}


@pytest.mark.parametrize("number", [None, 5], ids=["by-point", "by-number"])
async def test_an_element_without_text_is_refused_once_for_a_text_named_before(number, caplog):
    async with open_page(METER) as page:
        service = Service(page, [READ], index={5: "#bar"}, verdicts=["match"] * 4)
        assert not found(await service.call("#bar", expected_text="75%", element_index=5))
        with caplog.at_level(logging.INFO):
            told = await service.call("#bar", element_index=number)
        assert not found(told)
        assert "shows no text, but you said it shows '75%'" in told.error
        assert "signal: read-shows-no-text" in caplog.text
        label = await service.call("#said", expected_text="HTML Meter: (75%)")
        assert await page.locator(shipped(label)).get_attribute("id") == "said"


async def test_a_value_that_comes_later_passes_the_second_time():
    async with open_page(HTML) as page:
        service = _service(page, ["match"] * 3)
        assert not found(await service.call(".screen", expected_text="12.5"))
        assert not found(await service.call(".screen"))
        assert found(await service.call(".screen"))


async def test_the_last_call_of_an_element_is_not_refused_for_it():
    """A third failed call closes the element: the empty screen would be lost for good."""
    async with open_page(HTML) as page:
        service = _service(page, ["match"] * 3)
        for text in ("12.5", "0"):
            assert not found(await service.call(".screen", expected_text=text))
        assert found(await service.call(".screen"))


@pytest.mark.parametrize(
    "before, step, call",
    [
        (None, {}, {}),
        ("12.5", {"action": "get_attribute"}, {}),
        ("12.5", {"locate_only": True}, {"element_index": 5}),
    ],
    ids=["no-text-named", "an-attribute", "locate-only"],
)
async def test_other_calls_are_not_held_to_a_text(before, step, call, caplog):
    async with open_page(HTML) as page:
        service = Service(page, [{**SCREEN, **step}], index={5: ".screen"}, verdicts=["match"] * 3)
        if before:
            await service.call(".screen", expected_text=before)
        with caplog.at_level(logging.INFO):
            assert found(await service.call(".screen", **call))
    assert "read-shows-no-text" not in caplog.text


async def test_the_text_named_for_one_element_says_nothing_about_another():
    async with open_page(HTML) as page:
        service = Service(page, [SCREEN, {**SCREEN, "id": "elem_2"}], verdicts=["match"] * 3)
        assert not found(await service.call(".screen", expected_text="12.5"))
        assert found(await service.call(".screen", element_id="elem_2"))

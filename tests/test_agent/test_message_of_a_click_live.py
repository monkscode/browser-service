"""A read of the element we just clicked, for a text that element does not show and its document shows only since the
click ("check that the button says it was clicked", run a9e4baab of 31 Dec 2026): the one element that shows it is
asked about. Beside it every shape in which the read stays where the model pointed.

    pytest tests/test_agent/test_message_of_a_click_live.py -m integration
"""

import html

import pytest

from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = pytest.mark.integration

CLICK = {"id": "elem_1", "action": "click", "description": "button in the innermost frame"}
READ = {
    "id": "elem_2",
    "action": "get_text",
    "description": "button in the innermost frame",
    "shows": "clicked",
}
LAST = {"id": "elem_3"}


def _button(says="", also=""):
    """A button whose click writes ``says`` below it, and runs ``also``."""
    return (
        f"<fieldset><button id=go onclick=\"document.getElementById('msg').textContent='{says}';{also}\">Click Me</button>"
        "</fieldset><p id=msg></p><p id=note>Press it once</p>"
    )


def _framed(inner, name="f"):
    return f'<iframe id={name} width=800 height=500 srcdoc="{html.escape(inner, quote=True)}"></iframe>'


async def _read(
    page_html, verdicts, frame="", read=READ, at="#go", between=None, call=None, wait="#go"
):
    """(what the read ships, the facts the verifier got after the click) for a click on #go, then a read at ``at``."""
    async with open_page(page_html) as page:
        way = f"{frame} >>> " if frame else ""
        steps = [CLICK, *([between[0]] if between else []), read, LAST]
        service = Service(
            page, steps, {**({3: frame} if frame else {}), 7: way + "#go", 8: way + at}, ["match"]
        )
        await service.find(way + wait).wait_for()
        clicked = await service.call(way + "#go", element_index=7, expected_text="Click Me")
        assert found(clicked) and clicked.metadata["interaction_status"] == "auto_ok"
        if between:
            await service.call(between[1], element_id=between[0]["id"], expected_text=between[2])
        service.asked.clear()
        service.verdicts = list(verdicts)
        shown = await service.find(way + at).inner_text()
        result = await service.call(
            way + at,
            element_id="elem_2",
            **{"element_index": 8, "expected_text": shown, **(call or {})},
        )
        text = ""
        if found(result):
            outer, _, inner = shipped(result).rpartition(" >>> ")
            root = page.frame_locator(outer) if outer else page
            text = await root.locator(inner).inner_text()
        return text, service.asked, shipped(result)


@pytest.mark.parametrize("frame", ["", "#f"], ids=["page", "frame"])
async def test_the_read_moves_to_the_message(frame):
    page_html = _framed(_button("Button Clicked")) if frame else _button("Button Clicked")
    text, asked, locator = await _read(page_html, ["match"], frame)
    assert text == "Button Clicked"
    assert "Clicked" not in locator  # never by the text it reads
    assert [facts["tag"] for facts in asked] == ["p"]


@pytest.mark.parametrize("answer", ["mismatch", "unsure"])
async def test_only_on_the_checkers_word(answer):
    text, asked, _ = await _read(_button("Button Clicked"), [answer, "match"])
    assert text == "Click Me"
    assert [facts["tag"] for facts in asked] == ["p", "button"]


NAME = {"id": "elem_5", "action": "input", "value": "Ann", "description": "name field"}


@pytest.mark.parametrize(
    "page_html, extra, want",
    [
        # the button itself says it
        (_button("Button Clicked", "this.textContent='Clicked'"), {}, "Clicked"),
        (
            "<input type=button id=go value='Click Me' onclick=\"this.value='Clicked';"
            "document.getElementById('msg').textContent='Button Clicked'\"><p id=msg></p>",
            {"call": {"expected_text": "Clicked"}},
            "",  # a field has no inner text
        ),
        # the page said it before the click
        ("<p>Last clicked: never</p>" + _button("Button Clicked"), {}, "Click Me"),
        ("<p>Never clicked</p>" + _button("Thank you"), {}, "Click Me"),
        # two elements say it, or none does
        (
            _button(
                "Button Clicked", "document.getElementById('note').textContent='clicked 1 time'"
            ),
            {},
            "Click Me",
        ),
        (_button("Thank you"), {}, "Click Me"),
        # inside another word
        (_button("Unclicked"), {}, "Click Me"),
        # nobody sees it
        (
            _button("Button Clicked").replace("<p id=msg>", "<p id=msg style=display:none>"),
            {},
            "Click Me",
        ),
        # another element than the clicked one is read
        (_button("Button Clicked"), {"at": "#note"}, "Press it once"),
        # the plan names no text, or only looks for the element
        (_button("Button Clicked"), {"read": {**READ, "shows": ""}}, "Click Me"),
        (_button("Button Clicked"), {"read": {**READ, "locate_only": True}}, "Click Me"),
        # something else was done since
        (
            _button("Button Clicked") + "<input id=name placeholder=Name>",
            {"between": (NAME, "#name", "Name")},
            "Click Me",
        ),
        # it stands in another document
        (
            _button(
                "ok",
                "document.getElementById('f').contentDocument.querySelector('p').textContent='Button Clicked'",
            )
            + _framed("<p>empty</p>"),
            {},
            "Click Me",
        ),
    ],
    ids=[
        "says-it-itself",
        "says-it-as-its-value",
        "said-before",
        "said-before-alone",
        "two",
        "none",
        "inside-a-word",
        "hidden",
        "other-element",
        "no-text-planned",
        "locate-only",
        "typed-since",
        "other-document",
    ],
)
async def test_every_other_read_stays(page_html, extra, want):
    text, _, locator = await _read(page_html, ["match"] * 3, **extra)
    assert (locator, text) == (extra.get("at", "#go"), want)

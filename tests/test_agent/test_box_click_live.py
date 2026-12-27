"""A click on "the checkbox INPUT element for ...": words beside the box that tick nothing are refused (d19).

NLRF's planner is told to write a checkbox step so, often with a plain click. The rule refuses only when the
pick leads to no box AND every box of its own row takes the click in its middle; every other shape ships
as before, a drawn box without a role above all. Everything runs on the full cascade.

    pytest tests/test_agent/test_box_click_live.py -m fixture
"""

from unittest.mock import patch

import pytest

from browser_service.config import config
from browser_service.locators.step_target import names_a_box
from tests.test_agent.page_service import Service, found, open_page, shipped
from tests.test_agent.test_box_steps_live import HEAD, SHAPES, TOGGLE, _page

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

TELLS = "its row holds a real one: point at that box, not at the words beside it"
STEP = "the checkbox INPUT element for Terms in the list"
FLIP = (
    "onclick=\"const i=this.parentElement.querySelector('input'); i.checked=!i.checked; "
    "this.classList.toggle('on')\""
)
DRAW = 'style="display:inline-block;width:90px;height:26px;background:#cde"'
OVER = 'style="position:absolute;opacity:0;left:0;top:0;width:90px;height:26px"'


def _todo(other=True):
    """The row of TodoMVC: the box has opacity 0 and lies on top, its <label> belongs to nothing."""
    row = (
        '<li><div class="view"><input class="toggle" type="checkbox" data-testid="todo-item-toggle">'
        '<label class="{}" data-testid="todo-item-label">{}</label></div></li>'
    )
    return (
        "<style>li{position:relative;height:40px;list-style:none} .toggle{opacity:0;position:absolute;"
        "left:0;top:0;width:40px;height:40px} li label{margin-left:60px;display:block;height:40px}</style>"
        f"<ul>{row.format('t', 'Terms')}{row.format('o', 'Other') if other else ''}</ul>"
    )


# name -> (the row, what the agent points at, its box when that is not #b). Every pick is wrong: it ticks
# nothing.
DEAD = {
    "todo-row": (_todo(), ".t", "li:has(.t) input"),
    "visible-box": (
        "<ul><li><input id=b type=checkbox><label class=t>Terms</label></li></ul>",
        ".t",
    ),
    "the-row-itself": (
        "<ul><li class=t style='width:400px'><input id=b type=checkbox> Terms</li></ul>",
        ".t",
    ),
    "two-boxes": (
        "<table><tr><td><input id=b type=checkbox></td><td><input id=fav type=checkbox></td>"
        "<td><span class=t>Terms</span></td></tr></table>",
        ".t",
    ),
    "radio-group": (
        "<ul><li><input id=a type=radio name=r> <label>Free</label> <input id=b type=radio name=r> "
        "<label class=t>Terms</label></li></ul>",
        ".t",
    ),
    "drawn-by-role": (
        "<div role=row><span id=b role=checkbox aria-checked=false tabindex=0 "
        "onclick=\"this.setAttribute('aria-checked','true')\"><i>[ ]</i></span> <span class=t>Terms</span></div>",
        ".t",
    ),
    "inner-row": (
        "<ul><li>Group <ul><li><input id=b type=checkbox><label class=t>Terms</label></li></ul></li></ul>",
        ".t",
    ),
    "drawn-under-its-own-input": (
        f'<ul><li style="position:relative"><span class=t {DRAW}>Terms</span>'
        f"<input id=b type=checkbox {OVER}></li></ul>",
        ".t",
    ),
}

# name -> (the row, what the agent points at): shipped before the rule, and still.
KEPT = {
    "drawn-over-its-input": (
        f'<ul><li style="position:relative"><input id=b type=checkbox {OVER}><span class=t '
        f'style="position:relative;z-index:2;display:inline-block;width:90px;height:26px" {FLIP}>Terms'
        "</span></li></ul>",
        ".t",
    ),
    "drawn-beside-a-hidden-input": (
        f'<ul><li><input id=b type=checkbox style="display:none"><span class=t {DRAW} {FLIP}>Terms'
        "</span></li></ul>",
        ".t",
    ),
    "drawn-beside-an-off-screen-input": (
        '<ul><li><input id=b type=checkbox style="position:absolute;left:-999px">'
        f"<span class=t {DRAW} {FLIP}>Terms</span></li></ul>",
        ".t",
    ),
    "drawn-in-a-table": (
        f'<table><tr><td><input id=b type=checkbox style="display:none"><span class=t {DRAW} {FLIP}>'
        "Terms</span></td><td>x</td></tr></table>",
        ".t",
    ),
    "drawn-without-an-input": ('<div class="t cbx" onclick="clicks += 10">Terms</div>', ".t"),
    # the step means the drawn one, the real box beside it is another thing (a favourite, a row's select box)
    "drawn-radio-beside-a-real-box": (
        f"<ul><li><input type=radio name=r style='position:absolute;left:-999px'><span class=t {DRAW} {FLIP}>"
        "Terms</span><input id=fav type=checkbox></li></ul>",
        ".t",
    ),
    "drawn-switch-in-a-row-with-a-select-box": (
        "<table><tr><td><input id=fav type=checkbox></td><td>Ann</td><td><input type=checkbox "
        f"style='display:none'><span class=t {DRAW} {FLIP}>Terms</span></td></tr></table>",
        ".t",
    ),
    "tree-parent": (
        '<ul><li><span class=t style="display:inline-block;width:90px;height:20px" '
        'onclick="clicks += 10">Terms</span><ul><li><input type=checkbox id=c1><label for=c1>Child one'
        "</label></li></ul></li></ul>",
        ".t",
    ),
    "custom-element": (
        "<ul><li><x-box class=t>Terms</x-box></li></ul><script>customElements.define('x-box', class "
        "extends HTMLElement{connectedCallback(){this.attachShadow({mode:'open'}).innerHTML="
        "'<input type=checkbox id=in><slot></slot>'}})</script>",
        ".t",
    ),
    "radio-drawn": (
        '<fieldset><p><input type=radio name=r style="position:absolute;left:-999px">'
        f"<span class=t {DRAW} {FLIP}>Terms</span></p></fieldset>",
        ".t",
    ),
    "bootstrap-toggle-drawn": (f"<ul><li>{TOGGLE.replace('CHECKED', '')}</li></ul>", ".toggle div"),
    # shortcut of the rule: a row made of plain divs is no row
    "plain-div-row": (
        "<div class=line><input id=b type=checkbox> <label class=t>Terms</label></div>",
        ".t",
    ),
    # nothing takes the click in the middle of the box: nobody can say that the box is the target
    "box-under-a-bar": (
        "<ul><li><input id=b type=checkbox><label class=t style='margin-left:80px'>Terms</label></li></ul>"
        '<div style="position:fixed;left:0;top:0;width:90px;height:400px;background:#fff">bar</div>',
        ".t",
    ),
}


def _steps(description=STEP, action="click"):
    return [
        {"id": "elem_1", "action": action, "description": description},
        {"id": "elem_2", "action": "get_text", "description": "the last line"},
    ]


async def _click(page, at, numbered=True, description=STEP, service=None, **params):
    service = service or Service(page, _steps(description), index={5: at} if numbered else {})
    number = {"element_index": 5} if numbered else {}
    return service, await service.call(at, expected_text="Terms", **number, **params)


# A point on the drawn box under its own input is a point on the input.
@pytest.mark.parametrize(
    "name, numbered",
    [(n, True) for n in DEAD] + [(n, False) for n in DEAD if n != "drawn-under-its-own-input"],
)
async def test_words_that_tick_nothing_are_refused_and_never_clicked(name, numbered):
    row, at, *_ = DEAD[name]
    async with open_page(_page(row, False)) as page:
        _, first = await _click(page, at, numbered)
        assert not found(first), shipped(first)
        assert TELLS in first.extracted_content and TELLS in first.error
        assert first.metadata["include_screenshot"] is True
        assert await page.evaluate("clicks") == 0


@pytest.mark.parametrize("name", DEAD)
async def test_the_retry_on_the_box_ships_it_and_ticks_it_once(name):
    row, at, box = (*DEAD[name], "#b")[:3]
    async with open_page(_page(row, False)) as page:
        service, first = await _click(page, at)
        assert not found(first)
        service.index = {6: box}
        second = await service.call(box, element_index=6)
        assert found(second), second.extracted_content
        same = await page.locator(box).element_handle()
        assert await page.locator(shipped(second)).evaluate("(e, box) => e === box", same)
        assert await page.evaluate("clicks") == 1
        assert await page.locator(box).evaluate(
            "e => e.localName === 'input' ? e.checked : e.getAttribute('aria-checked') === 'true'"
        )


@pytest.mark.parametrize("name", KEPT)
async def test_every_other_shape_ships_as_before(name):
    row, at = KEPT[name]
    async with open_page(_page(row, False)) as page:
        _, result = await _click(page, at)
        assert found(result), result.extracted_content
        # never the other box of the row
        assert await page.locator(shipped(result)).evaluate("e => e.id") != "fav"


# Left out: a plain click on an input its library covers waits 30 s before the forced one, as it always did.
@pytest.mark.parametrize(
    "shape", [s for s in SHAPES if s not in ("icheck-box", "bootstrap-toggle")]
)
async def test_a_real_box_in_a_list_ships(shape):
    """Labels tied to a box, switches, iCheck, radios."""
    row, at, numbered = SHAPES[shape]
    row = row.replace("CHECKED", "").replace("STATE", "false")
    async with open_page(_page(f"<ul><li>{row}</li></ul>", False)) as page:
        _, result = await _click(page, at, numbered)
        assert found(result), result.extracted_content


ROW_CLICK = (
    "<table><tr onclick=\"const i=this.querySelector('input'); if (event.target !== i) "
    'i.checked = !i.checked"><td><input id=b type=checkbox></td><td class=n>Terms</td></tr></table>'
)


async def test_a_row_that_ticks_on_a_click_anywhere_reaches_the_box_on_the_retry():
    async with open_page(_page(ROW_CLICK, False)) as page:
        service, first = await _click(page, ".n")
        assert not found(first) and TELLS in first.extracted_content
        service.index = {6: "#b"}
        second = await service.call("#b", element_index=6)
        assert found(second) and await page.locator(shipped(second)).evaluate("e => e.id") == "b"
        assert await page.locator("#b").is_checked() and await page.evaluate("clicks") == 1


async def test_the_same_pick_again_ships_as_before_the_rule():
    """Nobody can see from outside that the row listens: an agent that insists is believed, once told."""
    async with open_page(_page(ROW_CLICK, False)) as page:
        service, first = await _click(page, ".n")
        assert not found(first)
        _, second = await _click(page, ".n", service=service, candidate_locator="css=td.n")
        assert found(second), second.extracted_content
        assert await page.locator("#b").is_checked() and await page.evaluate("clicks") == 1


@pytest.mark.parametrize("one, two", [("td.n", "span.s"), ("span.s", "td.n"), ("span.s", "tr")])
async def test_the_same_words_one_element_apart_are_the_same_pick(one, two):
    row = ROW_CLICK.replace("Terms", "<span class=s>Terms</span>")
    async with open_page(_page(row, False)) as page:
        service, first = await _click(page, one, candidate_locator=f"css={one}")
        assert not found(first)
        _, second = await _click(page, two, service=service, candidate_locator=f"css={two}")
        assert found(second), second.extracted_content
        assert await page.locator("#b").is_checked()


async def test_another_control_of_the_row_is_not_the_same_pick():
    """The row was refused; Delete inside it must not ship, and is never clicked."""
    row = (
        "<ul><li class=r style='width:500px'><input id=b type=checkbox><label class=t>Terms</label>"
        '<button class=del onclick="this.dataset.gone=1">Delete</button></li></ul>'
    )
    async with open_page(_page(row, False)) as page:
        service, first = await _click(page, ".r", candidate_locator="css=.r")
        assert not found(first) and TELLS in first.extracted_content
        service.index = {6: ".del"}
        second = await service.call(".del", element_index=6, candidate_locator="css=.del")
        assert not found(second), shipped(second)
        assert await page.locator(".del").get_attribute("data-gone") is None


async def test_an_element_this_rule_gave_up_on_comes_after_the_others():
    async with open_page(f"{HEAD}{_todo()}<p class=x>One</p><p class=y>Two</p>") as page:
        reads = [
            {"id": f"elem_{n}", "action": "get_text", "description": "the last line"}
            for n in (2, 3)
        ]
        service = Service(page, [_steps()[0], *reads], index={5: ".t", 6: ".o"})
        await service.call(".t", element_index=5, candidate_locator="css=.t")
        given_up = await service.call(".o", element_index=6, candidate_locator="css=.o")
        assert "recorded as NOT FOUND" in given_up.extracted_content
        two = await service.call(".x", element_id="elem_2", expected_text="One")
        assert two.long_term_memory.endswith("next: elem_3"), two.long_term_memory


async def test_another_dead_pick_after_the_refusal_is_not_found():
    async with open_page(HEAD + _todo()) as page:
        service, first = await _click(page, ".t")
        assert not found(first)
        service.index = {6: ".o"}
        second = await service.call(".o", element_index=6, expected_text="Other")
        assert not found(second) and "recorded as NOT FOUND" in second.extracted_content
        assert "its row holds a real one" in second.metadata["error"]
        assert await page.evaluate("clicks") == 0


async def test_the_refusal_is_told_also_when_another_refusal_came_first():
    """The one retry of a pick that missed the pointed element is not the retry of this rule."""
    row = f"{_todo(other=False)}<p><button class=far>Terms</button></p>"
    async with open_page(_page(row, False)) as page:
        steps = _steps()
        service = Service(page, steps, index={5: ".t", 7: "h1"})
        # the row named by the step is not the one of the candidate: refused, the element's first retry
        miss = await service.call(
            "h1", element_index=7, row_anchor_text="Terms", candidate_locator="css=button.far"
        )
        assert not found(miss) and "Point at the element itself" in miss.extracted_content
        _, told = await _click(page, ".t", service=service)
        assert not found(told) and TELLS in told.extracted_content
        assert "recorded as NOT FOUND" not in told.extracted_content


async def test_the_refusal_does_not_use_up_the_retry_of_another_refusal():
    row = f"{_todo(other=False)}<p><button class=far>Terms</button></p>"
    async with open_page(_page(row, False)) as page:
        service, told = await _click(page, ".t")
        assert not found(told) and TELLS in told.extracted_content
        service.index = {7: "h1"}
        miss = await service.call(
            "h1", element_index=7, row_anchor_text="Terms", candidate_locator="css=button.far"
        )
        assert not found(miss) and "recorded as NOT FOUND" not in miss.extracted_content


async def test_the_plans_words_decide_not_the_agents():
    async with open_page(_page(_todo(), False)) as page:
        _, result = await _click(page, ".t", description="the Terms label in the list")
        assert found(result), result.extracted_content
    async with open_page(_page(_todo(), False)) as page:
        service = Service(page, _steps(), index={5: ".t"})
        result = await service.call(
            ".t", element_index=5, expected_text="Terms", description="Terms in the list"
        )
        assert not found(result) and TELLS in result.extracted_content


@pytest.mark.parametrize("numbered", [True, False], ids=["number", "point"])
async def test_in_a_frame(numbered):
    row = _todo().replace('"', "'")
    async with open_page(
        f'<iframe id="f" width="600" height="300" srcdoc="{row}"></iframe>'
    ) as page:
        at = 'iframe[id="f"] >>> .t'
        service = Service(page, _steps(), index={1: "iframe", 5: at})
        result = await service.call(
            at, expected_text="Terms", **({"element_index": 5} if numbered else {})
        )
        assert not found(result) and TELLS in result.extracted_content


async def test_in_a_shadow_root():
    html = f"<div id=host></div><script>host.attachShadow({{mode: 'open'}}).innerHTML = `{_todo()}`</script>"
    async with open_page(html) as page:
        result = await Service(page, _steps()).call(".t", expected_text="Terms")
        assert not found(result) and TELLS in result.extracted_content


async def test_a_row_below_the_window_is_scrolled_to_as_the_click_would():
    row = f'<div style="height:3000px"></div>{_todo()}'
    async with open_page(_page(row, False)) as page:
        _, result = await _click(page, ".t")
        assert not found(result) and TELLS in result.extracted_content
        assert await page.evaluate("clicks") == 0


async def test_a_disabled_box_counts_as_the_box_of_the_row():
    """The words tick nothing either way; the retry ships the box itself."""
    row = "<ul><li><input id=b type=checkbox disabled><label class=t>Terms</label></li></ul>"
    async with open_page(_page(row, False)) as page:
        _, first = await _click(page, ".t")
        assert not found(first) and TELLS in first.extracted_content


async def test_without_the_fitness_rules_nothing_is_refused():
    async with open_page(_page(_todo(), False)) as page:
        with patch.object(config.locator, "enable_action_fit", False):
            _, result = await _click(page, ".t")
        assert found(result), result.extracted_content


@pytest.mark.parametrize(
    "words, box",
    [
        ("the checkbox INPUT element for 'Buy milk' in the todo list", True),
        ("the radio button INPUT element for 'male'", True),
        ("Radio input for male", True),
        ("check box input of the row", True),
        ("the 'What needs to be done?' text input field above the checkbox list", False),
        ("the label of the Terms checkbox", False),
        ("", False),
        (None, False),
    ],
)
def test_the_words_of_the_planner(words, box):
    assert names_a_box(words) is box

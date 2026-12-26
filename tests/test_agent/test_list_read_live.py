"""A read of a whole list: found by its whole text, never shipped as its one row (d06).

The agent points at a row (a plain <ul> has no number) and sends the list's text. Everything runs on real
pages through the full cascade.

    pytest tests/test_agent/test_list_read_live.py -m fixture
"""

import pytest

from browser_service.locators.list_read import names_a_list, whole_read
from browser_service.locators.read_target import ANCESTOR_TEXTS_JS, _confirmed_node, without_gaps
from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

CSS = "<style>body{margin:40px;font:16px Arial} li,.line,td{padding:12px} button{margin-left:300px}</style>"
LIST = "saved addresses list container on the page"
ROW = "Office address row in the saved addresses list"
HOME = ("Home", "12 Rosewood Lane, Portland", "home")
OFFICE = ("Office", "400 Market Street, Portland", "office")
BOTH = "Home 12 Rosewood Lane, Portland Delete Office 400 Market Street, Portland Delete"
ONE = "Office 400 Market Street, Portland Delete"
UL = '[data-testid="address-list"]'
NAMED = f"Your point is inside the box {UL}. If the step means all of it, call again with candidate_locator={UL}"


def _row(name, street, key, button="Delete"):
    end = f'<button data-testid="delete-{key}">{button}</button>' if button else ""
    return f'<li data-testid="address-{key}"><span class=n>{name}</span> <span class=s>{street}</span>{end}</li>'


def _list(*rows, attrs='data-testid="address-list"', button="Delete"):
    body = "".join(_row(*r, button) for r in rows)
    return f"{CSS}<main><h1>Saved Addresses</h1><ul {attrs}>{body}</ul></main>"


def _steps(words, **more):
    return [
        {"id": "elem_1", "action": "get_text", "description": words, **{"group": False, **more}},
        {"id": "elem_2", "action": "get_text", "description": "the last line"},
    ]


def _said(result):
    return " ".join((result.extracted_content or "").split())


async def _read(page, at, text, words=LIST, service=None, index=None, **params):
    service = service or Service(page, _steps(words), index=index)
    if text is not None:
        params["expected_text"] = text
    return service, await service.call(at, **params)


async def _is(page, result, target, frame=None):
    """The locator shipped finds one element, and it is ``target``."""
    root = page.frame_locator(frame) if frame else page
    locator = shipped(result)
    assert locator, _said(result)
    here = root.locator(locator.split(" >>> ")[-1])
    assert await here.count() == 1, locator
    wanted = await root.locator(target).element_handle()
    return await here.evaluate("(a, b) => a === b", wanted), locator


# --- the three d06 runs ------------------------------------------------------------------------------


@pytest.mark.parametrize("at", [f"{UL} li >> nth=0 >> .s", "li >> nth=1", "button >> nth=0"])
async def test_the_whole_text_with_the_point_on_a_row_is_the_list(at, caplog):
    async with open_page(_list(HOME, OFFICE)) as page:
        with caplog.at_level("INFO"):
            _, result = await _read(page, at, BOTH)
        assert found(result) and shipped(result) == UL, _said(result)
        assert "(signal: read-whole-list)" in caplog.text
        assert result.metadata["stability"] == "stable"
        assert result.metadata["element_info"]["tagName"] == "ul"


async def test_a_number_of_a_control_in_the_row_is_no_obstacle():
    async with open_page(_list(HOME, OFFICE)) as page:
        at = "[data-testid=delete-home]"
        _, result = await _read(page, at, BOTH, index={5: at}, element_index=5)
        assert found(result) and shipped(result) == UL, _said(result)


async def test_nothing_sent_then_the_named_box_and_a_word_of_it():
    """234ce91b: the first refusal names the list now, the second call can send it."""
    async with open_page(_list(HOME, OFFICE)) as page:
        service, first = await _read(page, "li >> nth=0 >> .s", None)
        assert not found(first) and NAMED in _said(first)
        _, second = await _read(
            page, "li >> nth=0 >> .s", "Home", service=service, candidate_locator=UL
        )
        assert found(second) and shipped(second) == UL, _said(second)


@pytest.mark.parametrize("text", ["Office", "Saved Addresses"])
async def test_a_text_of_elsewhere_with_the_point_on_a_row_names_the_list(text):
    """96cdd862 sent both, one after the other."""
    async with open_page(_list(HOME, OFFICE)) as page:
        service, first = await _read(page, "li >> nth=0", text)
        assert not found(first) and NAMED in _said(first)
        _, second = await _read(page, "li >> nth=0", BOTH, service=service, candidate_locator=UL)
        assert found(second) and shipped(second) == UL, _said(second)


async def test_the_address_alone_stays_refused():
    async with open_page(_list(HOME, OFFICE)) as page:
        _, result = await _read(page, "li >> nth=0 >> .s", None, candidate_locator=UL)
        assert not found(result) and "No element evidence" in _said(result)


# --- a list with one row -----------------------------------------------------------------------------


@pytest.mark.parametrize("params", [{}, {"candidate_locator": '[data-testid="address-office"]'}])
@pytest.mark.parametrize("button", ["Delete", ""], ids=["button", "words"])
async def test_one_row_ships_the_list_and_the_check_can_fail(params, button):
    text = f"Office 400 Market Street, Portland {button}".strip()
    async with open_page(_list(OFFICE, button=button)) as page:
        _, result = await _read(page, "li >> .s", text, **params)
        assert found(result) and shipped(result) == UL, (shipped(result), _said(result))
        assert result.metadata["element_info"]["tagName"] == "ul"
        await page.set_content(_list(HOME, OFFICE, button=button))
        assert "12 Rosewood Lane" in await page.locator(shipped(result)).inner_text()


@pytest.mark.parametrize("rows", [(OFFICE,), (HOME, OFFICE)], ids=["1", "2"])
async def test_a_step_that_means_one_row_never_gets_the_list(rows):
    """The row, or not found: as before the rule."""
    text = "Office 400 Market Street, Portland"
    async with open_page(_list(*rows, button="")) as page:
        _, result = await _read(page, "[data-testid=address-office] .s", text, ROW)
        office = "[data-testid=address-office]"
        assert not found(result) or (await _is(page, result, office))[0], shipped(result)
        assert "inside the box" not in _said(result)


async def test_one_row_of_a_dropdown_or_a_field_is_not_moved_to_the_list_around_it():
    html = f"{CSS}<ul><li><select id=cur><option>USD</option></select></li></ul>"
    async with open_page(html) as page:
        _, result = await _read(page, "#cur", "USD", "currency list")
        assert found(result) and (await _is(page, result, "#cur"))[0], shipped(result)
    drawn = f"{CSS}<ul id=bar><li><div class=cur>USD</div></li></ul>"
    async with open_page(drawn) as page:
        asked = {
            "words": "currency list",
            "text": "USD",
            "element_data": None,
            "by_index": False,
            "point": (90, 90),
        }
        for of_kind, moved in (("dropdown", False), ("collection", False), ("text", True)):
            result = {"found": True, "best_locator": "div.cur", "element_type": of_kind}
            settled = await whole_read(page, None, result, **asked)
            assert settled["best_locator"] == ("id=bar" if moved else "div.cur")


async def test_the_plans_words_decide():
    async with open_page(_list(OFFICE)) as page:
        _, result = await _read(page, "li >> .s", ONE, description="the Office row")
        assert shipped(result) == UL
    async with open_page(_list(OFFICE, button="")) as page:
        text = "Office 400 Market Street, Portland"
        _, result = await _read(page, "li >> .s", text, ROW, description="saved addresses list")
        assert not found(result) or (await _is(page, result, "li"))[0]


# --- the step names something else, or a list the page does not mark: as before the rule --------------


def _divs(*names):
    rows = "".join(f"<div class=line><p>{n}</p><p>Elm {i}</p></div>" for i, n in enumerate(names))
    return f'{CSS}<main><h1>Saved</h1><div class="grp"><div class="book">{rows}</div></div><p>x</p></main>'


@pytest.mark.parametrize("names", [("Home",), ("Home", "Work")], ids=["1-row", "2-rows"])
async def test_a_list_of_plain_divs_is_refused(names):
    """The page does not tell a list of one row from the row."""
    text = " ".join(f"{n} Elm {i}" for i, n in enumerate(names))
    async with open_page(_divs(*names)) as page:
        _, result = await _read(page, "p >> nth=0", text)
        assert not found(result) and "inside the box" not in _said(result)


@pytest.mark.parametrize(
    "words", ["the saved addresses container", "saved addresses", "results area"]
)
@pytest.mark.parametrize("text", [ONE, BOTH], ids=["a-row", "all"])
async def test_a_step_that_names_no_list_never_gets_a_row_or_a_list(words, text, monkeypatch):
    """With the text of one row its row would ship, and "no longer contains X" could never fail."""
    from browser_service.agent import actions

    async def off(page, frame, result, **_):
        return result

    got = []
    for rule in (actions.whole_read, off):
        monkeypatch.setattr(actions, "whole_read", rule)
        async with open_page(_list(HOME, OFFICE)) as page:
            _, result = await _read(page, "li >> nth=1 >> .s", text, words)
            got.append((found(result), shipped(result) if found(result) else _said(result)))
    with_rule, without = got
    assert with_rule == without


RESULTS = (
    "<h2>Results</h2><ul class=results><li><p>Desk</p><p>$20</p></li><li><p>Lamp</p></li></ul>"
)
# name -> (the page, the agent's point on a list the step does not mean, a text of that list)
WRONG = {
    "filters": (
        f"<h3>Filters</h3><ul class=filters><li><p>Brand</p></li><li><p>Colour</p></li></ul>{RESULTS}",
        ".filters p >> nth=0",
    ),
    "menu": (
        f"<nav><ul class=menu><li><span>Home</span></li><li><span>Desk</span></li></ul></nav>{RESULTS}",
        ".menu span >> nth=1",
    ),
    "nested": (
        "<ul class=results><li><p>Desk</p><ul class=sizes><li>S</li><li>M</li></ul></li><li>Lamp</li></ul>",
        ".sizes li >> nth=0",
    ),
    "tabs": (
        f"<ul class=tabs role=tablist><li><span>Results</span></li><li><span>Sold</span></li></ul>{RESULTS}",
        ".tabs span >> nth=0",
    ),
}


@pytest.mark.parametrize("name", WRONG)
async def test_a_list_the_step_does_not_mean_is_not_named(name):
    """The agent sends back what we name, and it ships."""
    html, at = WRONG[name]
    async with open_page(f"{CSS}{html}") as page:
        _, result = await _read(page, at, None, "search results list on the page")
        assert not found(result) and "inside the box" not in _said(result)


@pytest.mark.parametrize(
    "words, attrs, heading, named",
    [
        ("search results list", "class=searchResults", "", True),
        ("search results list", "class=c1", "<h2>12 results</h2>", True),
        ("orders table", "aria-label='Your orders'", "", True),
        ("the list", "class=results", "<h2>Results</h2>", False),
        ("item list", "class=item-box", "", False),
    ],
)
async def test_the_words_that_let_a_list_be_named(words, attrs, heading, named):
    html = f"{CSS}{heading}<ul id=u7 {attrs}><li><p>Desk</p></li><li>Lamp</li></ul>"
    async with open_page(html) as page:
        _, result = await _read(page, "p", None, words)
        assert not found(result) and ("inside the box" in _said(result)) is named, _said(result)


async def test_a_message_never_becomes_the_list_without_size_around_it():
    """Floating messages: the list is 0 x 0, a wait until it is visible would fail."""
    html = (
        "<ol class=toaster style='position:fixed;top:40px;left:40px;margin:0;padding:0;height:0;width:0'>"
        "<li class=toast style='position:absolute;width:300px;list-style:none'>Saved</li></ol>"
    )
    async with open_page(html) as page:
        _, result = await _read(page, ".toast", "Saved", "notifications list")
        assert (await _is(page, result, ".toast"))[0], shipped(result)


# --- the walk ----------------------------------------------------------------------------------------

ITEMS = "<li><p>Home</p><p>12 Elm St</p></li><li><p>Work</p><p>9 Oak Rd</p></li>"
WHOLE = "Home 12 Elm St Work 9 Oak Rd"
GRID = "".join(
    f"<div role=row><span role=gridcell>{a}</span><span role=gridcell>{b}</span></div>"
    for a, b in (("Ann", "39"), ("Bob", "45"))
)
HEAD = "<thead><tr><th>Name</th><th>Age</th></tr></thead>"
BODY = "<tbody><tr><td>Ann</td><td>39</td></tr><tr><td>Bob</td><td>45</td></tr></tbody>"
# name -> (the page, where the point is, the text sent, the words, the element that ships; None = refused)
WALK = {
    "hidden text in a row": (
        "<ul class=a><li><p>Home</p><p style='display:none'>gone</p><p>9 Oak</p></li><li>Work</li></ul>",
        "li p >> nth=0",
        "Home 9 Oak Work",
        LIST,
        "ul",
    ),
    "still loading": (
        "<ul class=a><li><p>Loading</p></li></ul>",
        "li p",
        WHOLE,
        LIST,
        None,
    ),
    "one row more than sent": (
        f"<ul class=a>{ITEMS}<li>Cabin</li></ul>",
        "li p >> nth=0",
        WHOLE,
        LIST,
        None,
    ),
    "cut at the end": (f"<ul class=a>{ITEMS}</ul>", "li p >> nth=0", WHOLE[:-6], LIST, None),
    "cut with dots": (f"<ul class=a>{ITEMS}</ul>", "li p >> nth=0", WHOLE[:-6] + "...", LIST, None),
    "two equal lists": (
        f"<div id=l><ul>{ITEMS}</ul></div><div id=r><ul>{ITEMS}</ul></div>",
        "#r li p >> nth=0",
        WHOLE,
        LIST,
        "#r ul",
    ),
    "nested lists, the inner one": (
        "<ul class=out><li><b>Fruit</b><ul class=in><li>Fig</li><li>Plum</li></ul></li></ul>",
        ".in li >> nth=0",
        "Fig Plum",
        "fruit list",
        "ul.in",
    ),
    "nested lists, the outer one": (
        "<ul class=out><li><b>Fruit</b><ul class=in><li>Fig</li><li>Plum</li></ul></li></ul>",
        ".in li >> nth=0",
        "Fruit Fig Plum",
        "food list",
        "ul.out",
    ),
    "a table with its header": (
        f"<table class=t>{HEAD}{BODY}</table>",
        "td >> nth=0",
        "Name Age Ann 39 Bob 45",
        "people table",
        "table",
    ),
    "a table, its rows only": (
        f"<table class=t>{HEAD}{BODY}</table>",
        "td >> nth=0",
        "Ann 39 Bob 45",
        "people table",
        "tbody",
    ),
    "a table of one row, its row only": (
        f"<table class=t>{HEAD}<tbody><tr><td>Ann</td><td>39</td></tr></tbody></table>",
        "td >> nth=0",
        "Ann 39",
        "people table",
        "tbody",
    ),
    "a grid of roles": (
        f"<div role=grid class=g>{GRID}</div>",
        "[role=gridcell] >> nth=0",
        "Ann 39 Bob 45",
        "people grid",
        "[role=grid]",
    ),
    "a dropdown listbox": (
        "<div role=listbox id=lb><div role=option>Red</div><div role=option>Blue</div></div>",
        "[role=option] >> nth=0",
        "Red Blue",
        "open colour options list",
        "#lb",
    ),
    "the whole page is the list": (
        f"<section class=s><ul class=a>{ITEMS}</ul></section>",
        "li p >> nth=0",
        WHOLE,
        LIST,
        "ul",
    ),
    "far below the box": (
        "<ul class=a><li><div><div><div><div><p><span>Home</span></p></div></div></div></div></li>"
        "<li>Work</li></ul>",
        "span",
        "Home Work",
        LIST,
        "ul",
    ),
    "emoji and a trailing full stop": (
        "<ul class=a><li><p>\U0001f3e0 Home</p></li><li>Work.</li></ul>",
        "li p",
        "\U0001f3e0 Home Work.",
        LIST,
        "ul",
    ),
    "no address but a path": (
        "<div><ul><li>A one</li><li>B two</li></ul><ul><li>A one</li><li>B two</li></ul></div>",
        "li >> nth=2",
        "A one B two",
        LIST,
        None,
    ),
    "a cell of two digits is not two cells": (
        "<table class=t><tr><td>1</td><td>2</td></tr></table>",
        "td >> nth=0",
        "12",
        "scores table",
        None,
    ),
}


@pytest.mark.parametrize("name", WALK)
async def test_the_walk(name):
    html, at, text, words, target = WALK[name]
    async with open_page(f"{CSS}{html}") as page:
        _, result = await _read(page, at, text, words)
        if target is None:
            assert not found(result), shipped(result)
        else:
            assert (await _is(page, result, target))[0], (shipped(result), _said(result))


async def test_the_body_is_never_the_box():
    async with open_page("<p>Home</p><p>Work</p>") as page:
        for words in (LIST, "page text"):
            _, result = await _read(page, "p >> nth=0", "Home Work", words)
            assert not found(result) and "candidate_locator=body" not in _said(result)


async def test_an_empty_list_is_left_to_the_rule_for_empty_displays():
    """No text can be sent for it: the point on it is enough, when the verifier agrees."""
    html = f"{CSS}<h1>Saved</h1><ul id=book style='height:80px;width:300px'></ul>"
    for verdict, ships in (("match", True), ("mismatch", False)):
        async with open_page(html) as page:
            service = Service(page, _steps(LIST), verdicts=[verdict])
            result = await service.call("ul")
            assert found(result) is ships, _said(result)
            assert not ships or (await _is(page, result, "ul"))[0]


async def test_in_a_frame():
    rows = "".join(_row(*r) for r in (HOME, OFFICE)).replace('"', "'")
    inner = f"<ul data-testid='address-list'>{rows}</ul>"
    async with open_page(
        f'<iframe id="f" width="900" height="400" srcdoc="{inner}"></iframe>'
    ) as page:
        frame = 'iframe[id="f"]'
        _, result = await _read(page, f"{frame} >>> .s", BOTH, index={1: "iframe"})
        assert found(result) and shipped(result) == f"{frame} >>> {UL}", _said(result)
        _, result = await _read(page, f"{frame} >>> .s", None, index={1: "iframe"})
        assert not found(result) and NAMED in _said(result)


async def test_in_a_shadow_root():
    html = f"<div id=host></div><script>host.attachShadow({{mode: 'open'}}).innerHTML = `{_list(HOME, OFFICE)}`</script>"
    async with open_page(html) as page:
        _, result = await _read(page, ".s >> nth=0", BOTH)
        assert found(result) and shipped(result) == UL, _said(result)


# --- what the rule never touches ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "step, params",
    [
        ({"group": True}, {}),
        ({"locate_only": True}, {}),
        ({"action": "get_attribute"}, {}),
        ({}, {"is_collection": True}),
    ],
    ids=["group", "locate-only", "attribute", "collection"],
)
async def test_groups_counts_and_attributes_pass_untouched(step, params, monkeypatch):
    from browser_service.agent import actions

    asked = []

    async def spy(page, frame, result, **kw):
        asked.append(kw)
        return result

    monkeypatch.setattr(actions, "whole_read", spy)
    async with open_page(_list(HOME, OFFICE)) as page:
        service = Service(page, _steps(LIST, **step))
        await service.call("li >> nth=0 >> .s", expected_text=BOTH, **params)
        assert asked == []
        await Service(page, _steps(LIST)).call("li >> nth=0 >> .s", expected_text=BOTH)
        assert len(asked) == 1


async def test_the_one_element_of_a_marked_group_is_not_moved_to_the_list(monkeypatch):
    """The plan says group, the agent says one: the words name the group, so they say nothing of the one."""
    from browser_service.agent import actions

    asked, real = [], actions.find_unique_locator_action

    async def finder(**kw):
        asked.append(kw)
        if len(asked) == 1:  # the group search leaves one element by a poor address
            return {"found": True, "best_locator": "li >> nth=0", "one_of_group": True}
        return await real(**kw)

    monkeypatch.setattr(actions, "find_unique_locator_action", finder)
    async with open_page(_list(OFFICE, button="")) as page:
        service = Service(page, _steps(LIST, group=True))
        text = "Office 400 Market Street, Portland"
        result = await service.call("li >> .s", expected_text=text, is_collection=False)
        assert [kw["step_description"] for kw in asked] == [LIST, ""]
        assert (await _is(page, result, "li"))[0], shipped(result)


async def test_a_step_that_names_no_list_gets_no_new_words():
    async with open_page(_list(HOME, OFFICE)) as page:
        _, result = await _read(page, "li >> nth=0 >> .s", "Nothing like it", ROW)
        assert not found(result) and "inside the box" not in _said(result)


async def test_a_page_that_does_not_answer_changes_nothing(monkeypatch):
    from browser_service.agent import actions

    async def broken(*_, **__):
        raise RuntimeError("gone")

    monkeypatch.setattr(actions, "whole_read", broken)
    async with open_page(_list(HOME, OFFICE)) as page:
        _, result = await _read(page, "li >> nth=0 >> .s", BOTH)
        assert not found(result) and "Semantic mismatch" in _said(result)


async def test_the_old_walk_still_ends_after_three_levels():
    deep = "<div id=t>x <div><div><div><div><b>John</b></div></div></div></div></div>"
    async with open_page(deep) as page:
        at = await page.locator("b").element_handle()
        assert (await _confirmed_node(at, "x John"))[0] is None
        node = (await _confirmed_node(at, "x John", whole=True))[0]
        assert node is not None and await node.evaluate("e => e.id") == "t"
        # and the walk by the whole text reads no text that is longer than the one sent
        above = await at.evaluate(ANCESTOR_TEXTS_JS, "Jo hn")
        assert [texts[0] for texts in above] == ["John"] * 4


# --- the words ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "words, a_list",
    [
        ("saved addresses list container on the page", True),
        ("address list in the saved addresses page", True),
        ("saved addresses list on the page", True),
        ("saved addresses list area", True),
        ("the list of saved addresses", True),
        ("Orders table (not the archive)", True),
        ("the 'Buy in bulk' list", True),
        ("results grid", True),
        ("the cart items container", False),
        ("container holding the saved addresses", False),
        ("list element for Milk", False),
        ("first item in the search results list", False),
        ("the first list item", False),
        ("product name in the results table", False),
        ("table row of Ann", False),
        ("product card container in the grid", False),
        ("todo list title", False),
        ("price list link", False),
        ("todo count text in the footer", False),
        ("", False),
        (None, False),
    ],
)
def test_the_words_that_name_a_list(words, a_list):
    assert names_a_list(words) is a_list


@pytest.mark.parametrize(
    "page_text, sent, same",
    [
        ("Portland\nDelete", "PortlandDelete", True),
        ("PortlandDelete", "Portland Delete", True),
        ("$\n5", "$5", True),
        ("1\t2", "12", False),
        ("Qty 2 3", "Qty 23", False),
        ("Home", "Home Work", False),
    ],
)
def test_spaces_do_not_count_but_a_gap_between_digits_does(page_text, sent, same):
    assert (without_gaps(page_text) == without_gaps(sent)) is same


# name -> (the page, the point, ONE row's whole text, the step): the row is itself a list or a table body
ALL_OF_A_ROW = {
    "a card that holds only a list": (
        "<ul class=cart><li class=a><ul class=as><li>Desk</li><li>$20</li></ul></li>"
        "<li class=b><ul class=bs><li>Lamp</li><li>$9</li></ul></li></ul>",
        ".as li >> nth=0",
        "Desk $20",
        "cart list",
    ),
    "a table in each row": (
        "<table class=cart><tr><td><table class='card a'><tr><td>Desk</td></tr><tr><td>$20</td></tr></table>"
        "</td></tr><tr><td><table class='card b'><tr><td>Lamp</td></tr></table></td></tr></table>",
        ".card.a td >> nth=0",
        "Desk $20",
        "cart table",
    ),
    "one table body a record": (
        "<table class=cart><tbody id=rec-a><tr><td>Desk</td><td>$20</td></tr></tbody>"
        "<tbody id=rec-b><tr><td>Lamp</td><td>$9</td></tr></tbody></table>",
        "#rec-a td >> nth=0",
        "Desk $20",
        "cart table",
    ),
}


@pytest.mark.parametrize("name", ALL_OF_A_ROW)
async def test_a_list_that_is_all_of_one_row_never_ships(name):
    html, at, text, words = ALL_OF_A_ROW[name]
    async with open_page(f"{CSS}<h1>Cart</h1>{html}") as page:
        _, result = await _read(page, at, text, words)
        assert not found(result), shipped(result)


@pytest.mark.parametrize(
    "words, attrs, heading, named",
    [
        ("task list", "id=u7 class=c1", "<h2>Tasks</h2>", True),
        ("user list on the page", "class=users", "", True),
        ("the book list", "class=books", "", True),
        ("contact list", "class=menu-container", "", False),
        ("list containing the saved addresses", "class=menu-container", "", False),
        ("list of users displayed on the page", "class='display compact'", "", False),
        ("user groups list", "class=list-group", "", False),
        ("list of the restaurant tables", "class='table table-striped'", "", False),
        ("the responses table", "class=table-responsive", "", False),
        ("your orders list", "id=u7 class=c1", "<h3>Your filters</h3>", False),
        ("saved addresses list below the navigation menu", "class=menu", "", False),
    ],
)
async def test_a_plural_names_the_list_and_a_class_for_its_looks_does_not(
    words, attrs, heading, named
):
    async with open_page(
        f"{CSS}{heading}<ul {attrs}><li><p>Home</p></li><li>Desk</li></ul>"
    ) as page:
        _, result = await _read(page, "p", None, words)
        assert ("inside the box" in _said(result)) is named, _said(result)

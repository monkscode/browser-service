"""Several matches ship only for a group (plan 2026-12-23, A2), through the registered action on real Chromium.

NLRF marks every element ``group: true | false``; no mark = an older NLRF, whose description words keep
voting. The mark or the model's own ``is_collection=true`` allows many matches; anything else is one
element, an empty flag included. Three local pages stand in for bench q06 (table rows), bench q10 (a
product list) and sweep d16 (one cell of a table), each with every mark, every flag, with and without
an index.

    pytest tests/test_agent/test_group_mark_live.py -m fixture
"""

import logging
from unittest.mock import AsyncMock, patch

import pytest

from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

TEAMS = ["Boston Bruins", "Buffalo Sabres", "Calgary Flames", "Chicago Blackhawks"]


def _table(names, tail="<td class='wins'>44</td>"):
    rows = "".join(f"<tr class='team'><td class='name'>{n}</td>{tail}</tr>" for n in names)
    return (
        "<h1>Hockey teams</h1><table class='table'><thead><tr><th>Team Name</th><th>Wins</th></tr>"
        f"</thead><tbody>{rows}</tbody></table>"
    )


def _shop(count):
    cards = "".join(
        f"<li><article class='product_pod'><a href='b{i}.html'><img alt='' width=60 height=60></a>"
        f"<h3><a href='b{i}.html' title='Book number {i}'>Book number {i}</a></h3></article></li>"
        for i in range(1, count + 1)
    )
    return f"<h1>All products</h1><section><ol class='row'>{cards}</ol></section>"


FRAME = "<style>iframe{width:900px;height:600px;border:0}</style><iframe id='app' srcdoc=\"%s\"></iframe>"
Q06 = "table rows with data in the results table"
Q10 = "book item containers in the main product grid"  # no collection word in it
D16 = "first team name cell in the search results table"
FLAGS = (None, False, True)

# (mark, flag) -> the pick matches many; every other pair must ship exactly one element.
MARKED = {(True, None), (True, False), (True, True), (False, True)}
WORDS = MARKED | {("none", True), ("none", None)}  # no mark: the description's words still vote
CASES = {
    "q06-rows": (_table(TEAMS), Q06, "tr.team", "Boston Bruins", WORDS | {("none", False)}),
    "q06-cell": (_table(TEAMS), Q06, "td.name", "Boston Bruins", WORDS),
    "q10-text": (_shop(4), Q10, "h3 a", "Book number 1", MARKED | {("none", True)}),
    "q10-wordless": (_shop(4), Q10, "article > a", None, MARKED | {("none", True)}),
    "d16": (_table(TEAMS), D16, "td.name", "Boston Bruins", WORDS),
}


def _element(description, mark, action="get_text"):
    element = {"id": "elem_1", "action": action, "description": description}
    return element if mark == "none" else {**element, "group": mark}


async def _count(page, result, frame=None):
    locator = shipped(result)
    if not locator:
        return 0
    if frame:
        assert locator.startswith(f"{frame} >>> ")
        return await page.frame_locator(frame).locator(locator.split(" >>> ")[1]).count()
    return await page.locator(locator).count()


@pytest.mark.parametrize("by_index", [True, False], ids=["index", "point"])
@pytest.mark.parametrize("case", CASES)
async def test_many_ship_only_for_a_group(case, by_index):
    html, description, at, text, many = CASES[case]
    got = {}
    async with open_page(html) as page:
        for mark in ("none", False, True):
            for flag in FLAGS:
                service = Service(page, [_element(description, mark)], index={5: at})
                result = await service.call(
                    at,
                    expected_text=text,
                    is_collection=flag,
                    **({"element_index": 5} if by_index else {}),
                )
                got[mark, flag] = await _count(page, result)
                if got[mark, flag] > 1:  # NLRF writes a loop by this word
                    assert result.metadata["element_type"] == "collection"
    assert {pair for pair, n in got.items() if n > 1} == many, got
    assert {n for pair, n in got.items() if pair not in many} == {1}, got


async def test_the_one_cell_is_the_one_the_agent_read():
    async with open_page(_table(TEAMS)) as page:
        service = Service(page, [_element(D16, False)], index={5: "td.name"})
        result = await service.call("td.name", expected_text="Boston Bruins", element_index=5)
        assert await page.locator(shipped(result)).inner_text() == "Boston Bruins"


@pytest.mark.parametrize("by_index", [True, False], ids=["index", "point"])
@pytest.mark.parametrize("mark, matches", [(True, 4), (False, 1)])
async def test_inside_a_frame(mark, matches, by_index):
    cell = "iframe >>> td.name"
    async with open_page(FRAME % _table(TEAMS)) as page:
        service = Service(page, [_element(D16, mark)], index={1: "iframe", 5: cell})
        result = await service.call(
            cell, expected_text="Boston Bruins", **({"element_index": 5} if by_index else {})
        )
        assert await _count(page, result, 'iframe[id="app"]') == matches


# --- one element that a list item's own address would call a group (rounds of 23 Dec: Haiku) ---

MENU = (
    "<style>li{width:300px}</style><h1>Country</h1><ul id='ui-id-1'>"
    + "".join(
        f"<li class='ui-menu-item'><div>{c}</div></li>" for c in ("India", "Indonesia", "Iran")
    )
    + "</ul>"
)
CART = "<h1>Cart</h1><ul><li><b>Blue shirt</b> x 1</li><li><b>Red shoes</b> x 2</li></ul>"


@pytest.mark.parametrize("mark", ["none", False], ids=["no-mark", "false"])
@pytest.mark.parametrize("flag", [None, False])
@pytest.mark.parametrize(
    "html, at, text",
    [(MENU, "li >> nth=0", None), (CART, "li >> nth=0", None), (CART, "li >> nth=1", "Red shoes")],
    ids=["menu", "cart", "cart-text"],
)
async def test_a_list_item_never_ships_its_whole_list(html, at, text, flag, mark):
    """An empty flag shipped ``role=listitem`` (2 matches) and ``ul > li`` (3) for one element."""
    async with open_page(html) as page:
        service = Service(page, [_element("the entry the user picks", mark)], index={5: at})
        result = await service.call(at, expected_text=text, is_collection=flag, element_index=5)
        assert await _count(page, result) <= 1


CUSTOMERS = _table(
    ["Asha Rao", "Ravi Shah", "Meera Iyer"],
    "<td><a href='#e' title='Edit'><i class='icon' style='padding:8px'></i></a></td>",
)


@pytest.mark.parametrize("flag", [None, False])
@pytest.mark.parametrize("by_index", [True, False], ids=["index", "point"])
async def test_an_icon_inside_one_row_never_ships_the_rows(flag, by_index):
    """16 of the 24 stored picks of table detection against the flag: an icon, and every row shipped."""
    async with open_page(CUSTOMERS) as page:
        at = "tr.team:nth-child(2) a"
        service = Service(
            page,
            [_element("Edit icon in the customer data table", False, "click")],
            index={5: at},
        )
        result = await service.call(
            at, is_collection=flag, **({"element_index": 5} if by_index else {})
        )
        assert found(result)
        assert await page.locator(shipped(result)).evaluate(
            "(e, row) => row.contains(e) && e.localName === 'a'",
            await page.locator("tr.team:nth-child(2)").element_handle(),
        )


# --- a group that holds one item now ---


@pytest.mark.parametrize("text", ["Blue shirt", None])
@pytest.mark.parametrize("flag", FLAGS)
async def test_a_group_of_one_ships_by_an_address_that_names_no_item(flag, text):
    """The mark allows many, it does not demand many: no text, no position, no item's own number."""
    html = "<h1>Results</h1><div class='list'><div class='result-line'>Blue shirt</div></div>"
    async with open_page(html) as page:
        service = Service(page, [_element("search results", True)], index={5: ".result-line"})
        result = await service.call(
            ".result-line", expected_text=text, is_collection=flag, element_index=5
        )
        assert shipped(result) == "div.result-line"
        assert [entry["locator"] for entry in result.metadata["all_locators"]] == [
            "div.result-line"
        ]


async def test_the_models_own_flag_still_refuses_one_element(caplog):
    """bs #86 stays for the model's own True without the mark."""
    html = "<h1>Results</h1><div class='list'><div class='result-line'>Blue shirt</div></div>"
    async with open_page(html) as page:
        service = Service(page, [_element("search results", "none")], index={5: ".result-line"})
        result = await service.call(".result-line", is_collection=True, element_index=5)
        assert not found(result)
        assert "one-element locator was refused" in result.metadata["error"]


@pytest.mark.parametrize(
    "card, at",
    [
        ("<div id='card-{i}'><p>Item {i}</p></div>", "#card-2"),
        ("<p><a href='/item/{i}'>Item {i}</a></p>", "p:nth-of-type(2) a"),
    ],
    ids=["numbered-id", "own-link"],
)
@pytest.mark.parametrize("text", ["Item 2", None])
async def test_one_item_of_an_unfound_group_is_refused(card, at, text):
    """bench q10's class: a test that counts one item where the page shows four is hollow."""
    html = "<h1>Shop</h1><main>" + "".join(card.format(i=i) for i in range(1, 5)) + "</main>"
    async with open_page(html) as page:
        service = Service(page, [_element("product cards", True)], index={5: at})
        result = await service.call(at, expected_text=text, element_index=5)
        assert not found(result)


# One element whose name ends in a plural ("order details"): NLRF marks it as a group. (name, page, selector, text)
PLURAL_NAMES = {
    "terms-index": ("Terms and Conditions heading", "#t2", "Terms and Conditions", {}),
    "terms-point": ("Terms and Conditions heading", "#t2", "Terms and Conditions", None),
    "terms-wordless": ("Terms and Conditions heading", "#t2", None, {}),
    "order-index": ("order details", "#order-1042", "Order 1042: 2 shirts", {}),
    "order-wordless": ("order details", "#order-1042", None, {}),
    "login-read": ("login error details", ".msg >> nth=1", "Wrong password", {}),
    "login-wait": ("login error details", ".msg >> nth=1", "Wrong password", {"locate_only": True}),
}
PLURAL_PAGE = (
    "<h2 id='t1'>Cookies</h2><h2 id='t2'>Terms and Conditions</h2><h2 id='t3'>Returns</h2>"
    "<div id='order-1042'>Order 1042: 2 shirts</div><p class='msg'>Welcome</p>"
    "<p class='msg'>Wrong password</p>"
)


@pytest.mark.parametrize("flag", FLAGS)
@pytest.mark.parametrize("shape", PLURAL_NAMES)
async def test_one_element_with_a_plural_name_ships_when_the_agent_says_it_is_one(shape, flag):
    """The agent sees the page: its explicit False on a marked step stands. An empty flag stays refused."""
    description, at, text, step = PLURAL_NAMES[shape]
    async with open_page(PLURAL_PAGE) as page:
        element = {**_element(description, True), **(step or {})}
        service = Service(page, [element], index={5: at})
        index = {} if step is None else {"element_index": 5}
        result = await service.call(at, expected_text=text, is_collection=flag, **index)
        way_out = (
            "is_collection=false if the step means this one element" in result.extracted_content
        )
        assert way_out is (flag is None)
        if flag is not False:
            assert not found(result)
            return
        assert found(result), result
        same = await service.find(at).element_handle()
        assert await _count(page, result) == 1
        assert await page.locator(shipped(result)).evaluate("(e, same) => e === same", same)
        # ... and by the locator a step without the mark gets, not by what the group search left over
        element.pop("group")
        plain = Service(page, [element], index={5: at})
        unmarked = await plain.call(at, expected_text=text, is_collection=False, **index)
        assert shipped(result) == shipped(unmarked)


async def test_the_agents_candidate_for_one_row_does_not_end_a_group_step():
    async with open_page(_table(TEAMS)) as page:
        service = Service(page, [_element(Q06, True)], index={5: "tr.team"})
        result = await service.call(
            "tr.team",
            expected_text="Boston Bruins",
            element_index=5,
            candidate_locator="tbody tr:nth-child(1)",
        )
        assert await _count(page, result) == 4


@pytest.mark.parametrize("flag", [None, False])
async def test_a_click_step_with_the_mark_still_clicks_one_control(flag):
    """The mark only allows: "account settings" names one link, and nobody clicks four at once."""
    nav = "<nav>" + "".join(
        f"<a class='nav-item' href='#{t}'>{t}</a> " for t in ("Home", "Settings")
    )
    async with open_page(nav + "</nav>") as page:
        at = "a >> nth=1"
        service = Service(page, [_element("account settings", True, "click")], index={5: at})
        result = await service.call(
            at, expected_text="Settings", is_collection=flag, element_index=5
        )
        assert await page.locator(shipped(result)).inner_text() == "Settings"


async def test_a_mark_that_is_no_boolean_is_no_mark():
    async with open_page(_table(TEAMS)) as page:
        service = Service(page, [_element(D16, "false")], index={5: "td.name"})
        result = await service.call("td.name", expected_text="Boston Bruins", element_index=5)
        assert await _count(page, result) == 4  # the older NLRF's answer: the words vote


# --- what the agent reads when only a many-match address exists ---


OFFER = "or is_collection=true if the step means all of them"


@pytest.mark.parametrize("action", ["get_text", "click"])
@pytest.mark.parametrize("by_index", [True, False], ids=["index", "point"])
async def test_the_reply_names_the_count_and_the_ways_out(by_index, action):
    """A click acts on one element: a list is no way out for it."""
    html = "<h1>News</h1><ul>" + "<li><p>Read more</p></li>" * 5 + "</ul>"
    async with open_page(html) as page:
        service = Service(page, [_element("the newest entry", False, action)], index={5: "li"})
        with patch(
            "browser_service.locators.smart_locator._find_element_by_expected_text",
            new=AsyncMock(return_value=None),
        ):
            result = await service.call(
                "li p", expected_text="Read more", **({"element_index": 5} if by_index else {})
            )
        assert not found(result)
        assert "it matches 5. Send the one you mean" in result.extracted_content
        assert (OFFER in result.extracted_content) is (action == "get_text")
        assert (OFFER in result.metadata["error"]) is (action == "get_text")


@pytest.mark.parametrize("action", ["get_text", "click", "input"])
async def test_the_reply_names_the_count_of_the_agents_own_candidate(action):
    html = "<h1>News</h1><ul>" + "<li class='n'><p>Read more</p></li>" * 5 + "</ul>"
    async with open_page(html) as page:
        service = Service(page, [_element("the newest entry", False, action)])
        result = await service.call(
            (1500, 900), expected_text="Read less", candidate_locator="li.n"
        )
        assert not found(result)
        assert "candidate_locator: it matches 5. Send the one you mean" in result.extracted_content
        assert (OFFER in result.extracted_content) is (action == "get_text")


# --- a role without a name ---

COUNT = (
    "<style>ul{height:60px} li{display:inline-block}</style><h1>Tasks</h1>"
    "<ul><li>All</li><li>Done</li></ul><main><p>1 item left!</p><p>1 item left!</p></main>"
)


async def _read_role(html, at, text, caplog):
    async with open_page(html) as page:
        service = Service(page, [_element("the number of open tasks", False)])
        with (
            caplog.at_level(logging.INFO),
            patch(
                "browser_service.locators.smart_locator._find_element_by_expected_text",
                new=AsyncMock(return_value=None),
            ),
        ):
            result = await service.call(at, expected_text=text)
        locator = shipped(result)
        return locator, (await page.locator(locator).inner_text() if locator else "")


async def test_a_nameless_role_that_does_not_show_the_text_goes_on(caplog):
    """``role=list`` shipped for a text the list does not hold."""
    locator, _ = await _read_role(COUNT, "ul", "1 item left!", caplog)
    assert locator is None
    assert "signal: nameless-role-text-rejected" in caplog.text


async def test_a_nameless_role_that_only_contains_the_text_goes_on(caplog):
    html = "<div role='main' style='height:300px'><h2>Tasks</h2><div>1 item left!</div></div>"
    locator, _ = await _read_role(html, "[role=main]", "1 item left!", caplog)
    assert locator != "role=main"
    assert "signal: nameless-role-text-rejected" in caplog.text


async def test_a_nameless_role_that_shows_exactly_the_text_ships(caplog):
    locator, text = await _read_role(
        "<div role='status'>Saved</div>", "[role=status]", "Saved", caplog
    )
    assert text == "Saved"
    assert "nameless-role-text-rejected" not in caplog.text

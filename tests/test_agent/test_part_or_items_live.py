"""A list the finder climbed to from one part of an item: the whole items, or that part of every item?

bench q10, 26 Dec 2026: the model pointed at the first title, the finder shipped ``ol > li``, the cards. A
small question to the element verifier settles it. Through the registered action on real Chromium; the
model behind the question is scripted.

    pytest tests/test_agent/test_part_or_items_live.py -m fixture
"""

import asyncio
import json
import time
from functools import partial
from types import SimpleNamespace

import pytest

from browser_service.agent import element_verifier
from tests.test_agent import page_service
from tests.test_agent.page_service import Service, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

TITLES = "book titles in the main book list in the center content area"
TITLE = "<h3><a href='b' title='Book number {i} in full'>Book number {i} ...</a></h3>"
SENT = "Book number 1 ..."


def _card(i, title=TITLE):
    return (
        f"<li class='col-xs-6'><article class='product_pod'><a href='b'><img alt='' width=60 height=60></a>"
        f"{title.format(i=i)}<p class='price'>£{i}.10</p><button>Add to basket</button></article></li>"
    )


def _shop(cards):
    return f"<h1>All products</h1><section><ol class='row'>{''.join(cards)}</ol></section>"


def _rows(rows):
    return f"<table><thead><tr><th>Name</th><th>Wins</th></tr></thead><tbody>{rows}</tbody></table>"


def _table(*rows):
    return _rows("".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows))


SHOP = _shop(_card(i) for i in range(1, 5))
TABLE = _table(*((f"Team {i}", f"{i}0") for i in range(1, 4)))
MENU = "<ul>" + "".join(f"<li><a href='#{i}'>Entry {i}</a></li>" for i in range(1, 4)) + "</ul>"
FRAME = "<style>iframe{width:900px;height:600px}</style><iframe id='app' srcdoc=\"%s\"></iframe>"


class Model:
    """Answers ``reads``; an exception is raised, None hangs, a list is no valid answer. ``first`` runs
    while the question is open."""

    def __init__(self, reads, first=None):
        self.reads, self.first, self.asked = reads, first, []

    async def ainvoke(self, messages, output_format=None):
        self.asked.append(json.loads(messages[-1].content))
        if self.first:
            await self.first()
        if self.reads is None:
            await asyncio.sleep(60)
        if isinstance(self.reads, Exception):
            raise self.reads
        return SimpleNamespace(completion=SimpleNamespace(reads=self.reads), usage=None)


@pytest.fixture
def serve(monkeypatch):
    """``ask(text, at)``: one call of the agent, which points at ``at``; ``ask.model`` can change its mind."""
    real = page_service.register_custom_actions

    def start(page, at, reads="part", words=TITLES, step=None, first=None):
        model = Model(reads, first)

        def register(*args, verifier_llm=None, **kwargs):
            llm = None if reads == "off" else model
            return real(*args, verifier_llm=llm, user_query="get " + words, **kwargs)

        monkeypatch.setattr(page_service, "register_custom_actions", register)
        element = {"id": "elem_1", "action": "get_text", "description": words, "group": True}
        index = {1: "iframe", 5: at} if " >>> " in at else {5: at}
        steps = [{**element, **(step or {})}, {**element, "id": "elem_2"}]
        service = Service(page, steps, index=index, verdicts=[])

        async def ask(text, at=at, **call):
            params = {"expected_text": text, "is_collection": True, "element_index": 5, **call}
            return await service.call(at, **params)

        ask.model = model
        return ask

    return start


@pytest.fixture
def read(serve):
    async def run(page, at, text, reads="part", words=TITLES, step=None, **call):
        ask = serve(page, at, reads, words, step)
        result = await ask(text, **call)
        return shipped(result), ask.model.asked, result

    return run


BY = pytest.mark.parametrize("by_index", [5, None], ids=["number", "point"])


@pytest.mark.parametrize("text", [SENT, "Book number 1 in full"])
@BY
async def test_the_titles_are_the_titles(read, by_index, text):
    async with open_page(SHOP) as page:
        best, asked, result = await read(page, "h3 a", text, element_index=by_index)
        assert best == "ol > li >> h3 > a"
        assert await page.locator(best).all_inner_texts() == [
            f"Book number {i} ..." for i in range(1, 5)
        ]
        assert result.metadata["element_type"] == "collection"
        assert [e["locator"] for e in result.metadata["all_locators"]] == [best]
        assert len(asked) == 1
        assert asked[0]["the_part_in_every_item"] == [f"Book number {i} ..." for i in range(1, 5)]
        assert asked[0]["first_items"][0] == "Book number 1 ... £1.10 Add to basket"
        assert len(asked[0]["first_items"]) == 3


async def test_a_point_beside_the_title_proves_nothing(read):
    """deepseek, 24 Dec: the text was right and the point lay below it."""
    async with open_page(SHOP) as page:
        best, asked, _ = await read(page, "p.price", SENT, element_index=None)
        assert (best, asked) == ("ol > li", [])


@BY
async def test_a_column_and_a_frame(read, by_index):
    async with open_page(TABLE) as page:
        words = "team names in the table"
        best, _, _ = await read(page, "td", "Team 1", words=words, element_index=by_index)
        assert await page.locator(best).all_inner_texts() == ["Team 1", "Team 2", "Team 3"]
    async with open_page(FRAME % SHOP) as page:
        best, asked, _ = await read(page, "iframe >>> h3 a", SENT, element_index=by_index)
        assert best == 'iframe[id="app"] >>> ol > li >> h3 > a'
        assert asked[0]["the_part_in_every_item"][3] == "Book number 4 ..."


async def test_the_facts_of_the_answer_are_the_parts(read):
    title = "<h3 class='name big'>Book number {i}</h3>"
    async with open_page(_shop(_card(i, title) for i in range(1, 4))) as page:
        _, _, result = await read(page, "h3", "Book number 1")
        info = result.metadata["element_info"]
        assert (info["tagName"], info["className"]) == ("h3", "name big")


PRICES = _shop(
    f"<li><h3>Lamp {i}</h3><s>£{old}</s> <b>£{now}</b></li>"
    for i, old, now in ((1, 10, 10), (2, 20, 15), (3, 30, 25))
)
CLUBS = _table(
    ("Harbour Street United", "Harbour Street City"), ("Old Mill", "Lake Park"), ("Fort", "Bay")
)
# the step's words, the page, where the model points, the text it sends, the column the step means
SAME_TEXT = {
    "the same number twice in the row": (
        "losses of every team",
        _table(("Reds", 10, 10), ("Blues", 7, 5), ("Greens", 5, 7)),
        "tr:nth-child(1) > td:nth-child(3)",
        "10",
        ["10", "5", "7"],
    ),
    "the same number in another column of an earlier row": (
        "losses of every team",
        _table(("Reds", 10, 5), ("Blues", 7, 10), ("Greens", 5, 7)),
        "tr:nth-child(2) > td:nth-child(3)",
        "10",
        ["5", "10", "7"],
    ),
    "the old price": ("current prices", PRICES, "b", "£10", ["£10", "£15", "£25"]),
    "a cut text": (
        "losing clubs",
        CLUBS,
        "td >> nth=1",
        "Harbour Street ...",
        ["Harbour Street City", "Lake Park", "Bay"],
    ),
}


@pytest.mark.parametrize("case", SAME_TEXT)
@BY
async def test_the_pointed_column_and_never_the_one_beside_it(read, case, by_index):
    """The number names the element, whatever else shows its text. A point can lie one cell off, and then
    the same text there says nothing."""
    words, html, at, text, column = SAME_TEXT[case]
    async with open_page(html) as page:
        best, asked, _ = await read(page, at, text, words=words, element_index=by_index)
        if by_index:
            assert await page.locator(best).all_inner_texts() == column
        else:
            assert best in ("tbody > tr", "ol > li") and asked == []


async def test_a_point_one_cell_off_ships_no_column(read):
    words, html, _, text, _ = SAME_TEXT["the same number twice in the row"]
    async with open_page(html) as page:
        at = "tr:nth-child(1) > td:nth-child(2)"
        best, asked, _ = await read(page, at, text, words=words, element_index=None)
        assert (best, asked) == ("tbody > tr", [])


@BY
async def test_a_text_the_pointed_cell_does_not_show_ships_no_column(read, by_index):
    async with open_page(_table(("Reds", 10, "10*"), ("Blues", 7, 5))) as page:
        best, asked, _ = await read(page, "td >> nth=2", "10", element_index=by_index)
        assert (best, asked) == ("tbody > tr", [])


@BY
async def test_a_title_shown_twice_in_its_card(read, by_index):
    title = "<figcaption>Book number {i}</figcaption><h3><a href='b'>Book number {i}</a></h3>"
    async with open_page(_shop(_card(i, title) for i in range(1, 4))) as page:
        best, _, _ = await read(page, "h3 a", "Book number 1", element_index=by_index)
        assert best == ("ol > li >> h3 > a" if by_index else "ol > li")


async def test_a_title_of_another_list_with_the_same_books(read):
    """The finder climbs from the first place that shows the text, here the list beside the pointed one."""
    popular = "<ul class='popular'>" + "".join(_card(i) for i in range(1, 3)) + "</ul>"
    async with open_page(popular + SHOP) as page:
        best, asked, _ = await read(page, "ol h3 a", SENT)
        assert (best, asked) == (".popular > li", [])


ITEMS = [
    "book cards in the main grid",
    "book titles and prices",
    "book prices in the main grid",
    "the items with a title",
]


@pytest.mark.parametrize("words", ITEMS)
async def test_the_items_stay_when_the_step_means_them(read, words):
    async with open_page(SHOP) as page:
        best, asked, _ = await read(page, "h3 a", SENT, reads="items", words=words)
        assert best == "ol > li"
        assert asked[0]["step"] == words and asked[0]["user_request"] == "get " + words


async def test_the_rows_stay_rows_when_the_model_sent_one_cell(read):
    """bench q06, Muse, 6 of 6 runs: the text of one cell for "table rows in the web table"."""
    async with open_page(_table(*((f"Cierra {i}", "Vega", f"3{i}") for i in range(1, 4)))) as page:
        words = "table rows in the web table"
        best, asked, _ = await read(page, "td", "Cierra 1", reads="items", words=words)
        assert best in ("tbody tr", "tbody > tr")
        assert asked[0]["first_items"][0] == "Cierra 1 Vega 31"


async def test_the_question_shows_a_long_item_beyond_its_name(read):
    """Cut at 80 characters, an item with a long name reads like the name alone."""
    name = "Wireless noise cancelling headphones, " * 4 + "model {i}"
    async with open_page(_shop(_card(i, f"<h3>{name}</h3>") for i in range(1, 4))) as page:
        _, asked, _ = await read(page, "h3", name.format(i=1))
        assert asked[0]["first_items"][0] == name.format(i=1) + " £1.10 Add to basket"
        assert asked[0]["the_part_in_every_item"][0] == name.format(i=1)


@pytest.mark.parametrize("reads", ["unsure", "titles", ["part"], RuntimeError("down"), None, "off"])
async def test_no_clear_answer_changes_nothing(read, reads, monkeypatch):
    if reads is None:
        quick = partial(element_verifier.step_reads, timeout_s=0.2)
        monkeypatch.setattr(element_verifier, "step_reads", quick)
    async with open_page(SHOP) as page:
        best, asked, result = await read(page, "h3 a", SENT, reads=reads)
        assert best == "ol > li" and result.metadata["found"]
        assert len(asked) == (0 if reads == "off" else 1)


async def test_a_list_that_goes_away_during_the_question_costs_seconds(serve):
    async with open_page(SHOP) as page:
        ask = serve(page, "h3 a", first=lambda: page.evaluate("document.body.innerHTML = ''"))
        start = time.monotonic()
        await ask(SENT)
        assert len(ask.model.asked) == 1 and time.monotonic() - start < 12


@pytest.mark.parametrize("said, best", [("part", "ol > li >> h3 > a"), ("items", "ol > li")])
async def test_an_answer_stands_for_the_element(serve, said, best):
    """Asked again, a model may be unsure or say the other thing: the first real answer counts."""
    async with open_page(SHOP) as page:
        ask = serve(page, "h3 a", said)
        assert shipped(await ask(SENT)) == best
        for later in ("unsure", "items" if said == "part" else "part"):
            ask.model.reads = later
            assert shipped(await ask(SENT)) == best
        assert len(ask.model.asked) == 1
        await ask(SENT, element_id="elem_2")  # another step reads something else
        assert len(ask.model.asked) == 2


@pytest.mark.parametrize("silent", ["unsure", RuntimeError("down")])
async def test_no_answer_is_asked_again(serve, silent):
    async with open_page(SHOP) as page:
        ask = serve(page, "h3 a", silent)
        assert shipped(await ask(SENT)) == "ol > li"
        ask.model.reads = "part"
        assert shipped(await ask(SENT)) == "ol > li >> h3 > a"
        assert len(ask.model.asked) == 2


async def test_another_part_is_another_question(serve):
    """A step that reads the prices, the title pointed at first: "items" is no answer about the price."""
    async with open_page(SHOP) as page:
        ask = serve(page, "h3 a", "items", words="book prices in the main grid")
        assert shipped(await ask(SENT)) == "ol > li"
        ask.model.reads = "part"
        assert shipped(await ask("£1.10", at="p.price", element_index=None)) == "ol > li >> p.price"


# what the agent sends in its second call, after the titles shipped
LATER = {
    "a point beside it": {"at": "p.price", "element_index": None},
    "no text": {"text": None},
    "its own address of the cards": {"at": "article", "candidate_locator": "article.product_pod"},
}


@pytest.mark.parametrize("frame", ["", "iframe >>> "], ids=["page", "frame"])
@pytest.mark.parametrize("case", LATER)
async def test_whole_items_never_replace_the_part(serve, case, frame):
    call = {"text": SENT, **LATER[case]}
    async with open_page(FRAME % SHOP if frame else SHOP) as page:
        ask = serve(page, frame + "h3 a")
        titles = shipped(await ask(SENT))
        assert titles.endswith("ol > li >> h3 > a")
        call["at"] = frame + call.get("at", "h3 a")
        assert shipped(await ask(**call)) == titles


async def test_the_part_of_the_shown_items_stays_too(serve):
    """Two of the four cards are hidden and the test counts two: the address ends in `visible=true`."""
    cards = [_card(i) for i in range(1, 5)]
    cards[2:] = [card.replace("<li ", "<li hidden ") for card in cards[2:]]
    async with open_page(_shop(cards)) as page:
        ask = serve(page, "h3 a", step={"expects_count": 2})
        titles = shipped(await ask(SENT))
        assert titles == "ol > li >> h3 > a >> visible=true"
        assert shipped(await ask(**LATER["no text"])) == titles


async def test_another_address_of_the_titles_may_replace_the_part(serve):
    async with open_page(SHOP) as page:
        ask = serve(page, "h3 a")
        await ask(SENT)
        assert shipped(await ask(SENT, candidate_locator="h3 a")) == "h3 a"


async def test_an_answer_counts_only_while_the_parts_show_the_same(serve):
    """A sale starts after the titles shipped: the link is a badge now in two cards."""

    def cards(*rows):
        return _links(*([LINK.format(t=a), f"<b>{b}</b><p>£1</p>"] for a, b in rows))

    async with open_page(cards(("Book 1", ""), ("Book 2", ""), ("Book 3", ""))) as page:
        ask = serve(page, "li a")
        assert shipped(await ask("Book 1")) == "ul > li >> a"
        await page.set_content(cards(("Book 1", ""), ("SALE", "Book 2"), ("SALE", "Book 3")))
        ask.model.reads = "items"
        assert shipped(await ask(None)) == "ul > li"
        assert shipped(await ask("Book 1")) == "ul > li"
        assert len(ask.model.asked) == 2


async def test_a_page_that_changes_during_the_question_gets_no_part(serve):
    async with open_page(SHOP) as page:
        badge = "document.querySelectorAll('h3 a')[1].textContent = 'SALE'"
        ask = serve(page, "h3 a", first=lambda: page.evaluate(badge))
        assert shipped(await ask(SENT)) == "ol > li"
        ask.model.reads = "unsure"
        assert shipped(await ask(SENT)) == "ol > li"
        assert len(ask.model.asked) == 2  # the first answer was not kept


async def test_an_outer_list_is_not_the_items_of_the_part(serve):
    shelves = "".join(
        f"<li class='shelf'><h2>Shelf {s}</h2><ul class='in'>"
        + "".join(f"<li class='bk'><a href='#'>Book {s}{i}</a><p>£{i}</p></li>" for i in (1, 2))
        + "</ul></li>"
        for s in (1, 2)
    )
    async with open_page(f"<ul class='shelves'>{shelves}</ul>") as page:
        ask = serve(page, "li.bk a")
        assert shipped(await ask("Book 11")) == ".in > li >> a"
        own = await ask("Shelf 1", at="h2", candidate_locator="li.shelf")
        assert shipped(own) == ".shelves > li"


LINK = "<a href='b'>{t}</a>"


def _links(*rows):
    return "<ul>" + "".join("<li>" + "".join(row) + "</li>" for row in rows) + "</ul>"


def _li(n, *more):
    return [*more, f"<span>Book {n}</span>", f"<span>£{n}.10</span>"]


SPAN = _rows(
    "<tr><td rowspan=2>East</td><td>Team 1</td></tr><tr><td>Team 2</td></tr>"
    "<tr><td>West</td><td>Team 3</td></tr>"
)
SOLD = "<h4>Sold</h4>"
# A model that always says "part": the page's own shape must refuse a wrong part.
NEVER = {
    "a badge before one title": (_links(_li(1), _li(2, "<span>SALE</span>"), _li(3)), "Book 1"),
    "a pinned link in one card": (
        _links(
            [LINK.format(t="Book 1"), LINK.format(t="Read 1")],
            [LINK.format(t="Pinned"), LINK.format(t="Book 2"), LINK.format(t="Read 2")],
        ),
        "Book 1",
    ),
    "two links in every card, a badge first in one": (
        _links(
            [LINK.format(t="Book 1"), LINK.format(t="Read 1")],
            [LINK.format(t="SALE"), LINK.format(t="Book 2")],
        ),
        "Book 1",
    ),
    "a cell over two rows": (SPAN, "East"),
    "no title in one card": (_shop([_card(1), _card(2), _card(3, SOLD)]), SENT),
    "two titles in one card": (_shop([_card(1), _card(2, TITLE + TITLE)]), SENT),
    "no title in one card, two in the next": (
        _shop([_card(1), _card(2, SOLD), _card(3, TITLE + TITLE)]),
        SENT,
    ),
    "a card without a title around another card": (
        "<ol><li><p>News</p><ol><li><h3>Book 1</h3><p>£1</p></li></ol></li><li><h3>Book 2</h3></li></ol>",
        "Book 1",
    ),
    "the winner's cell, at home and away": (
        _rows(
            "<tr><td class='win'>Reds</td><td>3-1</td><td>Blues</td></tr>"
            "<tr><td>Hawks</td><td>0-2</td><td class='win'>Lions</td></tr>"
        ),
        "Reds",
    ),
    "the winner's link, at home and away": (
        _table(
            ("<a class='win' href='b'>Reds</a>", "3-1", LINK.format(t="Blues")),
            (LINK.format(t="Hawks"), "0-2", "<a class='win' href='b'>Lions</a>"),
        ),
        "Reds",
    ),
    "the winner's class, first and second in its card": (
        _links(
            ["<span class='win'>Reds</span>", "<i>v</i>", "<span>Blues</span>"],
            ["<span>Hawks</span>", "<i>v</i>", "<span class='win'>Lions</span>"],
        ),
        "Reds",
    ),
    "the best result, in its own column": (
        _rows(
            "<tr><td>Alpha</td><td>191</td><td class='best'>142</td></tr>"
            "<tr><td>Beta</td><td class='best'>177</td><td>188</td></tr>"
        ),
        "142",
    ),
    "an empty title": (_shop([_card(1), _card(2, "<h3><a href='b'></a></h3>")]), SENT),
}


@pytest.mark.parametrize("case", NEVER)
async def test_a_part_that_is_not_the_same_in_every_item_never_ships(read, case):
    html, text = NEVER[case]
    async with open_page(html) as page:
        best, asked, _ = await read(page, f"text={text.rstrip('.')} >> nth=0", text)
        assert best in ("ol > li", "ul > li", "tbody > tr") and asked == []


async def test_a_badge_of_another_kind_is_no_hindrance(read):
    cards = [_card(1), _card(2, "<span class='badge'>SALE</span>" + TITLE), _card(3)]
    async with open_page(_shop(cards)) as page:
        best, _, _ = await read(page, "h3 a", SENT)
        assert await page.locator(best).all_inner_texts() == [
            f"Book number {i} ..." for i in (1, 2, 3)
        ]


async def test_a_badge_in_the_titles_place_is_shown_to_the_model(read):
    """One link in every card, but in one card the link is a badge: only the texts tell."""
    page_html = _links(
        [LINK.format(t="Book 1"), "<p>£1</p>"],
        [LINK.format(t="SALE"), "<b>Book 2</b><p>£2</p>"],
        [LINK.format(t="Book 3"), "<p>£3</p>"],
    )
    async with open_page(page_html) as page:
        best, asked, _ = await read(page, "li a", "Book 1", reads="unsure")
        assert asked[0]["the_part_in_every_item"] == ["Book 1", "SALE", "Book 3"]
        assert best == "ul > li"


# (page, selector, text, more): the model is not asked, and today's answer ships
UNASKED = {
    "its own address of the part": (SHOP, "h3 a", SENT, {"candidate_locator": "h3 a"}, "h3 a"),
    "its own address of the cards": (
        SHOP,
        "article",
        SENT,
        {"candidate_locator": "article.product_pod"},
        "article.product_pod",
    ),
    "a count": (SHOP, "h3 a", SENT, {"step": {"locate_only": True}}, "ol > li"),
    "the whole card's text": (
        SHOP,
        "article",
        "Book number 1 ... £1.10 Add to basket",
        {},
        "ol > li",
    ),
    "items that show nothing else": (MENU, "li a", "Entry 1", {}, "ul > li"),
    "no text": (SHOP, "h3 a", None, {}, "ol > li"),
}


@pytest.mark.parametrize("case", UNASKED)
async def test_no_question_where_there_is_none(read, case):
    html, at, text, more, expected = UNASKED[case]
    async with open_page(html) as page:
        best, asked, _ = await read(page, at, text, **more)
        assert (best, asked) == (expected, [])


async def test_a_click_step_is_never_asked(read):
    async with open_page(SHOP) as page:
        step = {"action": "click", "group": False}
        best, asked, _ = await read(page, "h3 a", SENT, step=step, is_collection=None)
        assert asked == [] and best not in ("ol > li >> h3 > a", "ol > li")


async def test_a_secret_on_the_page_is_not_sent(read):
    cards = [_card(1, TITLE + "<p nlrf-secret>hunter2</p>"), _card(2), _card(3)]
    async with open_page(_shop(cards)) as page:
        _, asked, _ = await read(page, "h3 a", SENT)
        assert asked and "hunter2" not in json.dumps(asked)


@pytest.mark.parametrize(
    "title, expected",
    [
        ("<div class='t'>Book number {i}</div>", "ol > li >> div.t"),
        ("<h3 id='t{i}'>Book number {i}</h3>", "ol > li"),  # a numbered id is no address for all
    ],
)
async def test_a_title_known_by_its_class_or_by_a_numbered_id(read, title, expected):
    async with open_page(_shop(_card(i, title) for i in range(1, 4))) as page:
        best, _, _ = await read(page, "text=Book number 1", "Book number 1")
        assert best == expected


HEAD = "<tr><th>Team</th><th>Wins</th><th>Losses</th></tr>"
FIRST = "<td>Reds</td>"
# (the table's head, the first cell of its first row, the header the question names for the pointed second column)
HEADS = {
    "a header": (HEAD, FIRST, "Wins"),
    "a title over the header": ("<tr><th colspan=3>League</th></tr>" + HEAD, FIRST, "Wins"),
    "no header": ("", FIRST, None),
    "no header, the names in th": ("", "<th>Reds</th>", None),
    "groups over the header": (
        "<tr><th rowspan=2>Team</th><th colspan=2>Home</th></tr><tr><th>Wins</th><th>Losses</th></tr>",
        FIRST,
        None,
    ),
    "a spanning header": ("<tr><th>Team</th><th colspan=2>Results</th></tr>", FIRST, None),
    "a filter row under it": (HEAD + "<tr>" + "<th><input></th>" * 3 + "</tr>", FIRST, None),
    "a secret header": (HEAD.replace("<th>Wins", "<th nlrf-secret>Wins"), FIRST, None),
}


@pytest.mark.parametrize("frame", ["", "iframe >>> "], ids=["page", "frame"])
@pytest.mark.parametrize("case", HEADS)
async def test_the_question_names_the_column(read, case, frame):
    """The model cannot tell wins from losses by "10, 7, 5"."""
    head, first, name = HEADS[case]
    blues = first.replace("Reds", "Blues")
    html = (
        f"<table><thead>{head}</thead><tbody><tr>{first}<td>10</td><td>4</td></tr>"
        f"<tr>{blues}<td>7</td><td>6</td></tr></tbody></table>"
    )
    async with open_page(FRAME % html if frame else html) as page:
        _, asked, _ = await read(page, frame + "td:text-is('10')", "10", words="losses")
        assert asked[0]["the_part_in_every_item"] == ["10", "7"]
        assert asked[0].get("column_header_of_the_part") == name


@pytest.mark.parametrize("expects, page_count", [(4, None), (5, 4)])
async def test_the_count_of_the_page_is_read_off_the_titles(read, expects, page_count):
    async with open_page(SHOP) as page:
        best, _, result = await read(page, "h3 a", SENT, step={"expects_count": expects})
        assert best == "ol > li >> h3 > a"
        assert result.metadata.get("page_count") == page_count


def _products(*prices, cart=True, card="<span class='price'>{p}</span>"):
    """The shop of run 80e63dd0: the model names the card by its number and the price by its own address."""
    amount = "<span class='woo-amount amount'><bdi><span>$</span>{p}</bdi></span>"
    cards = "".join(
        f"<li class='product type-{i}'><a class='loop-link' href='p{i}'><h2>Strap {i} foot</h2>"
        f"{card.format(p=amount.format(p=price) if price else '')}</a><a href='add{i}'>Add</a></li>"
        for i, price in enumerate(prices, 5)
    )
    head = f"<header><a href='cart'>{amount.format(p='0.00')}</a></header>" if cart else ""
    return f"{head}<ul class='products'>{cards}</ul>"


PRICE_STEP = "price elements for each product in the product listing"
WOO = _products("5.00", "7.00", "14.00")
SHOWN_PRICES = ["$5.00", "$7.00", "$14.00"]


@pytest.mark.parametrize("card", [1, 2], ids=["the-card-with-the-text", "another-card"])
@pytest.mark.parametrize(
    "own", ["css=.product .price", "css=span.woo-amount.amount", "li.product > a > .price"]
)
@pytest.mark.parametrize("frame", ["", "iframe >>> "], ids=["page", "frame"])
async def test_the_price_in_a_card_named_by_the_agents_own_address(read, own, card, frame):
    async with open_page(FRAME % WOO.replace('"', "'") if frame else WOO) as page:
        at = f"{frame}li:nth-child({card}) > a.loop-link"
        best, asked, result = await read(page, at, "$5.00", words=PRICE_STEP, candidate_locator=own)
        root, inner = (
            (page.frame_locator("#app"), best.split(" >>> ")[1]) if frame else (page, best)
        )
        assert await root.locator(inner).all_inner_texts() == SHOWN_PRICES
        told = [text.replace(" ", "") for text in asked[0]["the_part_in_every_item"]]
        assert told == SHOWN_PRICES
        assert result.metadata["element_info"]["tagName"] == "span"


async def test_a_word_that_every_part_shares_may_stand_in_the_address(read):
    html = _products("5.00", "7.00", card="<span>{p}</span>").replace("</bdi>", " reviews</bdi>")
    async with open_page(html) as page:
        own = "css=.product bdi:has-text('reviews')"
        call = {"words": "review count of each product", "candidate_locator": own}
        best, asked, _ = await read(page, "li:nth-child(1) > a.loop-link", "$5.00 reviews", **call)
        assert len(asked) == 1
        assert await page.locator(best).all_inner_texts() == ["$5.00 reviews", "$7.00 reviews"]


OWN = "css=.product .price"
KEPT_WHOLE = {
    "a card without a price": (_products("5.00", "", "14.00"), OWN, "$5.00"),
    "two prices in a card": (
        _products("5.00", "7.00", card="<s class='price'>$9</s><b class='price'>{p}</b>"),
        OWN,
        "$5.00",
    ),
    "a text no price shows": (WOO, OWN, "$6.00"),
    "the text of the card": (WOO, OWN, "Strap 5 foot $5.00"),
    "an address of the page's head": (WOO, "header .amount", "$0.00"),
    "the price itself in the address": (
        _products("5.00", "5.00"),
        "css=.product .price:has-text('$5.00')",
        "$5.00",
    ),
    "a place in the card": (WOO, ".product .price >> nth=0", "$5.00"),
}


@pytest.mark.parametrize("case", KEPT_WHOLE)
async def test_the_card_stays_when_its_part_is_not_certain(read, case):
    html, own, text = KEPT_WHOLE[case]
    async with open_page(html) as page:
        at = "li:nth-child(1) > a.loop-link"
        best, asked, _ = await read(page, at, text, words=PRICE_STEP, candidate_locator=own)
        assert asked == []
        assert best is None or "price" not in best


async def test_the_cards_stay_when_the_step_reads_them(read):
    async with open_page(WOO) as page:
        call = {"words": "product cards", "reads": "items", "candidate_locator": OWN}
        best, asked, _ = await read(page, "a.loop-link", "$5.00", **call)
        assert best == ".loop-link" and len(asked) == 1


async def test_a_card_found_by_its_point_is_no_proof(read):
    async with open_page(WOO) as page:
        call = {"words": PRICE_STEP, "candidate_locator": OWN, "element_index": None}
        _, asked, _ = await read(page, "a.loop-link h2", "$5.00", **call)
        assert asked == []

"""A read in a row that the agent names never ships the value it reads, through the registered action.

"The price on its page is the same as the price in the list" (29 Dec 2026, books.toscrape.com) shipped
``li:has-text("Soumission") >> text="£50.10"``: a new price fails that test on a right page. The words of the row
stay, the element in it is named by its own tag and class. Each address is read again with another value.
A step that counts ("the third book") keeps its place, unless its own words name the row.

    pytest tests/test_agent/test_read_in_a_row_live.py -m fixture
"""

import pytest

from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]


def shop(*prices):
    cards = "".join(
        f"<li class='col'><article class='product_pod'><h3><a href='c/{i}' title='{name}'>{name}</a></h3>"
        f"<div class='product_price'><p class='price_color'>{price}</p><p class='instock'>In stock</p>"
        "<form><button>Add to basket</button></form></div></article></li>"
        for i, (name, price) in enumerate(zip(("Attic", "Velvet", "Soumission", "Sharp"), prices))
    )
    return (
        f"<style>li{{float:left;width:220px;list-style:none}}</style><ol class='row'>{cards}</ol>"
    )


LIST = shop("£51.77", "£53.74", "£50.10", "£47.82")
TWICE = shop("£50.10", "£53.74", "£50.10", "£47.82")
LABELLED = LIST.replace("<p class='instock'>", "<p class='instock' aria-label='In stock'>")
FACTS = "<table class='facts'><tbody>{}</tbody></table>".format(
    "".join(
        f"<tr><th>{name}</th><td>{value}</td></tr>"
        for name, value in (("UPC", "6957f4"), ("Price (excl. tax)", "£50.10"), ("Tax", "£0.00"))
    )
)
CARD = "li:nth-of-type(3)"
PRICE = f"{CARD} .price_color"
IN_ROW = 'li:has-text("Soumission") >> p.price_color'
THIRD = "article.product_pod >> nth=2 >> p.price_color"
STEP = "price text of the third book item in the book list"
CELL = "tr:nth-of-type(2) td"


async def _ask(page, at, text="£50.10", row="Soumission", number=True, words=STEP, **call):
    """One call, its answer. ``at``: what the agent points at, by its number or by the point alone."""
    kind = {k: call.pop(k) for k in ("action", "locate_only") if k in call}
    step = {"id": "elem_1", "action": "get_text", "description": words, "group": False, **kind}
    index = {1: "iframe", 7: at} if ">>>" in at else {7: at}
    service = Service(page, [step, {"id": "elem_2"}], index=index)
    if number:
        call["element_index"] = 7
    return await service.call(at, expected_text=text, row_anchor_text=row, **call)


async def _reads(page, best, value, new="£12.34"):
    """The address finds the value now, and the new one after a change."""
    frame, _, inner = best.rpartition(" >>> ")
    element = (page.frame_locator(frame) if frame else page).locator(inner)
    assert await element.inner_text() == value
    await element.evaluate("(e, t) => { e.textContent = t; }", new)
    return await element.count() == 1 and await element.inner_text() == new


# --- every way a read finds its element in a row ------------------------------------------------------------------


@pytest.mark.parametrize("number", [True, False], ids=["number", "point"])
@pytest.mark.parametrize(
    "html, at, row, words, want",
    [
        (LIST, PRICE, "Soumission", STEP, THIRD),
        (TWICE, PRICE, "Soumission", STEP, THIRD),
        (LIST, PRICE, "Soumission", "price text", IN_ROW),
        (TWICE, PRICE, "Soumission", "price text", IN_ROW),
        (FACTS, CELL, "Price (excl. tax)", "price text", 'tr:has-text("Price (excl. tax)") >> td'),
    ],
    ids=["counted", "counted-twice", "list", "price-twice", "table"],
)
async def test_the_pointed_value_is_named_by_its_own_place(html, at, row, words, want, number):
    async with open_page(html) as page:
        best = shipped(await _ask(page, at, row=row, words=words, number=number))
        assert best == want
        assert await _reads(page, best, "£50.10")


async def test_the_words_in_the_named_row():
    """The point is on the card, the price stands in two: the row says which one."""
    async with open_page(TWICE) as page:
        best = shipped(await _ask(page, f"{CARD} h3", number=False))
        assert best == THIRD
        assert await _reads(page, best, "£50.10")


@pytest.mark.parametrize("frame", ["", 'iframe[id="shop"] >>> '], ids=["page", "frame"])
async def test_an_attribute_that_holds_the_value(frame):
    html = f'<iframe id="shop" width="1200" height="400" srcdoc="{LABELLED}"></iframe>'
    async with open_page(html if frame else LABELLED) as page:
        await (page.frame_locator("#shop") if frame else page).locator("li").first.wait_for()
        at = f"{frame and '#shop >>> '}{CARD} .instock"
        best = shipped(await _ask(page, at, "In stock", words="stock of the third book"))
        assert best == f"{frame}article.product_pod >> nth=2 >> p.instock"
        assert await _reads(page, best, "In stock", "Sold out")


async def test_the_second_call_of_the_run():
    """The first point hits the card and is refused, the second one hits the price."""
    async with open_page(LIST) as page:
        step = {"id": "elem_1", "action": "get_text", "description": STEP, "group": False}
        service = Service(page, [step, {"id": "elem_2"}], verdicts=["match"])
        call = {"expected_text": "£50.10", "row_anchor_text": "Soumission"}
        assert not found(await service.call(f"{CARD} article", **call))
        assert shipped(await service.call(PRICE, **call)) == THIRD


async def test_its_own_test_id_in_the_row():
    html = TWICE.replace("<p class='price_color'>", "<p data-test='price'>")
    async with open_page(html) as page:
        best = shipped(await _ask(page, f"{CARD} [data-test=price]", words="price text"))
        assert best == 'li:has-text("Soumission") >> [data-test="price"]'


async def test_boxes_inside_the_row():
    """The nearest repeated box lies inside the row; its number on the page is no better than the row's."""
    chips = "<ul>{}</ul>".format(
        "".join(
            f"<li>{n}<div class='chip'><b class='kind{n}'>{v}</b></div><div class='chip'><i>x</i></div></li>"
            for n, v in (("Ann", "£1.10"), ("Bob", "£2.20"), ("Cy", "£3.30"))
        )
    )
    async with open_page(chips) as page:
        best = shipped(await _ask(page, "li:nth-of-type(2) b", "£2.20", "Bob", words="its price"))
        assert best.startswith('li:has-text("Bob") >> ') and "nth" not in best
        assert await _reads(page, best, "£2.20")


CHIP = "<div class='chip'><span class='v'>{}</span></div>"
TWO_ALIKE = {
    "list": ("<ul>{}</ul>", "<li><b>{}</b>{}{}</li>", "li:nth-of-type(2) .chip >> nth={} >> .v"),
    "table": (
        "<table><tbody>{}</tbody></table>",
        "<tr><td>{}</td><td>{}{}</td></tr>",
        "tr:nth-of-type(2) .chip >> nth={} >> .v",
    ),
    "deeper-twin": (
        "<ul>{}</ul>",
        "<li><b>{}</b>{}<section>{}</section></li>",
        "li:nth-of-type(2) .chip >> nth={} >> .v",
    ),
}


@pytest.mark.parametrize("child", [0, 1], ids=["first", "second"])
@pytest.mark.parametrize("page_kind", TWO_ALIKE)
async def test_two_like_children_of_the_named_row(page_kind, child):
    """The row by its name, the child by its place inside it: after a new sort it is still Bob's."""
    around, row, at = TWO_ALIKE[page_kind]
    prices = {"Ann": ("£1.10", "£1.20"), "Bob": ("£2.10", "£2.20"), "Cy": ("£3.10", "£3.20")}

    def html(*names):
        return around.format(
            "".join(row.format(n, *(CHIP.format(p) for p in prices[n])) for n in names)
        )

    price = prices["Bob"][child]
    async with open_page(html("Ann", "Bob", "Cy")) as page:
        best = shipped(await _ask(page, at.format(child), price, "Bob", words="its price"))
        assert 'has-text("Bob")' in best and "£" not in best
        await page.set_content(html("Bob", "Cy", "Ann"))
        assert await _reads(page, best, price)


# --- a step that counts -------------------------------------------------------------------------------------------


def people(*rows, mark=""):
    """A table; ``mark``: an attribute of each second cell."""
    body = "".join(f"<tr><td>{a}</td><td {mark}>{b}</td><td>{c}</td></tr>" for a, b, c in rows)
    return f"<table><tbody>{body}</tbody></table>"


BACH, SMITH = ("Bach", "Frank", "$51"), ("Smith", "John", "$50")
FIRST_NAME = "tr:nth-of-type(1) td:nth-of-type(2)"
PLACE = "tbody > tr >> nth=0 >> td:nth-of-type(2)"
OF_BACH = 'tr:has-text("Bach") >> td:nth-of-type(2)'
SAID = {"description": "name in the row containing 'Bach'"}  # the agent's words, no row text


@pytest.mark.parametrize("number", [True, False], ids=["number", "point"])
@pytest.mark.parametrize(
    "words, said, want, later",
    [
        ("cell in the first row and second column", {}, PLACE, "John"),
        ("cell in the first row", SAID, PLACE, "John"),
        ('first "name" link in the row containing "Bach"', {}, OF_BACH, "Frank"),
        ('first "name" link in the row containing "Bach"', SAID, OF_BACH, "Frank"),
        ("first name cell", {}, OF_BACH, "Frank"),
    ],
    ids=["counts", "counts-said", "counts-and-names-it", "counts-and-names-it-said", "neither"],
)
async def test_a_step_that_counts_keeps_its_place(words, said, want, later, number):
    """The sort of the page breaks later: a test of the first row must see it."""
    async with open_page(people(BACH, SMITH)) as page:
        row = None if said else "Bach"
        best = shipped(await _ask(page, FIRST_NAME, "Frank", row, number, words, **said))
        assert best == want
        await page.set_content(people(SMITH, BACH))
        assert await page.locator(best).inner_text() == later


@pytest.mark.parametrize("number", [True, False], ids=["number", "point"])
@pytest.mark.parametrize(
    "words, want",
    [
        ("name in the first row", "div.old >> tbody > tr >> nth=0 >> td.first-name"),
        ("first name in the second table", 'tr:has-text("Bach") >> td.first-name'),
    ],
    ids=["counts", "neither"],
)
async def test_a_row_address_without_the_value(words, want, number):
    """The name stands in two tables, its class in one: nothing behind the row's words holds the value."""
    marked = people(BACH, SMITH, mark="class='first-name'")
    async with open_page(f"{people(BACH, SMITH)}<div class='old'>{marked}</div>") as page:
        best = shipped(await _ask(page, f".old {FIRST_NAME}", "Frank", "Bach", number, words))
        assert best == want
        assert await _reads(page, best, "Frank")


@pytest.mark.parametrize("text", ["John", None], ids=["text", "no-text"])
async def test_a_test_id_in_a_row_that_the_step_counts(text):
    async with open_page(people(SMITH, BACH, mark="data-testid='name'")) as page:
        best = shipped(await _ask(page, FIRST_NAME, text, "Smith", words="cell in the first row"))
        assert best == PLACE


async def test_a_bare_number_is_a_place():
    """ "row 3" counts, also when a cell of that row shows 3."""
    rows = people(("1", "John", "$50"), ("2", "Ann", "$51"), ("3", "Frank", "$52"))
    async with open_page(rows) as page:
        at = "tr:nth-of-type(3) td:nth-of-type(2)"
        best = shipped(await _ask(page, at, "Frank", "3", words="name in row 3"))
        assert best == "tbody > tr >> nth=2 >> td:nth-of-type(2)"


async def test_the_agents_own_row_address_stays():
    """It names the row on purpose and holds no value: as in 1.0.85."""
    async with open_page(people(BACH, SMITH)) as page:
        call = {"words": "cell in the first row", "candidate_locator": OF_BACH}
        assert shipped(await _ask(page, FIRST_NAME, "Frank", "Bach", **call)) == OF_BACH


# --- the row's words are no way back in ---------------------------------------------------------------------------


@pytest.mark.parametrize("number", [True, False], ids=["number", "point"])
@pytest.mark.parametrize(
    "value, shown",
    [("£2.50", "<sup>£</sup>2<sup>.50</sup>"), ("IN STOCK", "In stock")],
    ids=["in-parts", "upper-case"],
)
async def test_a_value_only_the_rows_words_hold(value, shown, number):
    """Nothing behind the row holds it: the page draws it in parts, or in capitals."""
    items = "".join(
        f"<li><b>{n}</b> <span class='v'>{v}</span></li>"
        for n, v in (("Ann", "Gone"), ("Bob", shown), ("Cy", "Sold"))
    )
    style = "<style>.v{text-transform:uppercase}</style>"
    async with open_page(f"{style}<ul>{items}</ul>") as page:
        at = "li:nth-of-type(2) .v"
        best = shipped(await _ask(page, at, value, f"Bob {value}", number, "what it says"))
        assert best == "li >> nth=1 >> span.v"
        assert await _reads(page, best, value, "NEW")


@pytest.mark.parametrize("row", ["Soumission £50.10", "£50.10"], ids=["with-it", "only-it"])
async def test_a_row_named_with_the_value(row):
    async with open_page(LIST) as page:
        best = shipped(await _ask(page, PRICE, row=row))
        assert "£50.10" not in best
        assert await _reads(page, best, "£50.10")


async def test_the_words_of_the_step_name_the_row_first():
    rows = (("Doe", "Jason", "$100.00"), ("Doe", "Ann", "$7.00"), ("Ray", "Bob", "$8.00"))
    async with open_page(people(*rows)) as page:
        words = "amount in the Jason Doe row"
        at = "tr:nth-of-type(1) td:nth-of-type(3)"
        best = shipped(await _ask(page, at, "$100.00", "Jason", words=words))
        assert best == 'tr:has-text("Doe"):has-text("Jason") >> td:nth-of-type(3)'


# --- what stays ---------------------------------------------------------------------------------------------------


async def test_a_check_of_a_named_text_keeps_the_text():
    async with open_page(LIST) as page:
        words = "£50.10 in the row of Soumission"
        best = shipped(await _ask(page, PRICE, words=words, locate_only=True))
        assert "£50.10" in best


async def test_a_click_keeps_the_text():
    async with open_page(LIST) as page:
        at = f"{CARD} button"
        words = "Add to basket button of Soumission"
        best = shipped(await _ask(page, at, "Add to basket", action="click", words=words))
        assert best.startswith('li:has-text("Soumission") >> ') and "Add to basket" in best


async def test_an_address_without_the_value_stays():
    """The row's name is a part of the value: only what stands behind the row's words counts."""
    rows = "".join(
        f"<tr><td>{n}</td><td data-testid='mail'>{n.lower()}@x.com</td></tr>"
        for n in ("Jason", "Tim")
    )
    async with open_page(f"<table><tbody>{rows}</tbody></table>") as page:
        at = "tr:nth-of-type(1) [data-testid=mail]"
        best = shipped(await _ask(page, at, "jason@x.com", "Jason", words="the mail"))
        assert best == 'tr:has-text("Jason") >> [data-testid="mail"]'


async def test_a_shadow_root_keeps_what_it_has():
    """No address but its words works there: they stay, as without a row."""
    html = """<x-list></x-list><script>customElements.define('x-list', class extends HTMLElement {
      constructor() { super(); this.attachShadow({mode: 'open'}).innerHTML =
        '<ul><li><b>Ann</b><i>x</i><i>£1.10</i></li><li><b>Bob</b><i>x</i><i>£2.20</i></li></ul>'; } })</script>"""
    async with open_page(html) as page:
        result = await _ask(
            page, "li:nth-of-type(2) i:nth-of-type(2)", "£2.20", "Bob", number=False
        )
        assert found(result)
        assert await page.locator(shipped(result)).inner_text() == "£2.20"

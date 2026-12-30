"""Three right elements that were found and refused in the night of 30 Dec 2026, and beside each the wrong one that stays refused.

- the total of a cart (run dc4116e1): the checker read "item 1 of 2" off two sections of the page and took the total for
  the price of the first product. The finder ships it; the facts are what is tested here;
- the cart link of a shop (run efbb9958): its words stand in a <span> beside the number of articles;
- the weight in a cell of ptable.com (run 9c54d165): the page hides the cell's texts from the pointer.

    pytest tests/test_agent/test_right_pick_refused_live.py -m integration
"""

import pytest

from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = pytest.mark.integration

CART = """
<section class="container content-section"><h2 class="section-header">CART</h2>
  <div class="cart-row"><span class="cart-item cart-header">ITEM</span><span class="cart-price cart-header">PRICE</span></div>
  <div class="cart-items"><div class="cart-row"><div class="cart-item"><span class="cart-item-title">Essence Mascara</span></div>
    <span class="cart-price">$9.99</span><div class="cart-quantity"><input value=1><button>REMOVE</button></div></div></div>
  <div class="cart-total"><strong class="cart-total-title">Total</strong> <span class="cart-total-price">$9.99</span></div>
  <button class="btn-purchase">PURCHASE</button></section>
<section class="container content-section"><h2 class="section-header">PRODUCTS</h2><div class="shop-items">
  <div class="shop-item"><b class="shop-item-title">Essence Mascara</b><div class="shop-item-details">
    <span class="shop-item-price">$9.99</span><button>ADD TO CART</button></div></div>
  <div class="shop-item"><b class="shop-item-title">Eyeshadow</b><i class="sale">SALE</i><div class="shop-item-details">
    <span class="shop-item-price">$19.99</span><button>ADD TO CART</button></div></div></div></section>
"""


async def _facts(target, action="get_text", text=None, html=CART):
    """What the checker is shown of ``target``."""
    async with open_page(html) as page:
        step = {"id": "elem_1", "description": "cart total price text", "action": action}
        service = Service(page, [step], index={7: target}, verdicts=["match"])
        result = await service.call(target, element_index=7, expected_text=text)
        assert found(result), result.error
        return service.asked[0]


async def test_the_total_of_a_cart_is_no_item_of_a_list():
    facts = await _facts(".cart-total-price", text="$9.99")
    assert "item_position" not in facts
    assert facts["item_text"] == "Total $9.99"


async def test_the_price_in_the_cart_shows_its_own_product():
    # the wrong pick for "cart total": the words beside it say so better than "1 of 2" did
    facts = await _facts(".cart-items .cart-price", text="$9.99")
    assert "item_position" not in facts
    assert facts["item_text"] == "Essence Mascara $9.99 REMOVE"


@pytest.mark.parametrize(
    "target, text, item, position",
    [
        (".shop-item:nth-child(1) .shop-item-price", "$9.99", "Essence Mascara", "1 of 2"),
        (".shop-item:nth-child(2) .shop-item-price", "$19.99", "Eyeshadow", "2 of 2"),
        # a mark only one product has: the box it stands in is in every one
        (".sale", "SALE", "Eyeshadow", "2 of 2"),
    ],
    ids=["price", "second-price", "sale-mark"],
)
async def test_a_product_keeps_its_place(target, text, item, position):
    facts = await _facts(target, text=text)
    assert facts["item_position"] == position
    assert item in facts["item_text"]


CARDS = "".join(
    f"<div class=card><h3>{name}</h3>{price}</div>"
    for name, price in (
        ("Shirt", "<div class=price><span class=now>$20</span></div>"),
        (
            "Shoes",
            "<div class='price sale'><s class=was>$50</s> <span class='now cut'>$30</span></div>",
        ),
        ("Hat", "<div class=price><span class=now>$10</span></div>"),
    )
)
PANELS = "".join(
    f"<section class=panel><h2>{name}</h2><div class={kind}><b class={kind}-sum>$9.99</b> <i class={kind}-tax>$1.00</i></div></section>"
    for name, kind in (("Cart", "cart"), ("Last order", "last"))
)


@pytest.mark.parametrize("target, text", [(".was", "$50"), (".cut", "$30")])
async def test_the_one_product_on_sale_keeps_its_name_and_its_place(target, text):
    facts = await _facts(target, text=text, html=CARDS)
    assert (facts["item_text"], facts["item_position"]) == ("Shoes $50 $30", "2 of 3")


async def test_another_figure_beside_it_does_not_say_what_it_is():
    facts = await _facts(".last-sum", text="$9.99", html=PANELS)
    assert "item_position" not in facts
    assert facts["item_text"] == "Last order $9.99 $1.00"


LINK = "<a href='/cart' class='ico-cart'>{}</a>"
SHOP = (
    "<div class=header-links><ul><li><a href='/register'>Register</a></li><li>{}</li></ul></div>"
    "<div class=footer><ul><li>{}</li></ul></div>"
    "<script>window.hits = []; document.addEventListener('click', (e) => {{ e.preventDefault();"
    " hits.push(e.target.closest('a, button').textContent.trim()); }});</script>"
)
LABEL = "<span class=cart-label>Shopping cart</span> <span class=cart-qty>(1)</span>"


async def _click(html, target, text, **more):
    async with open_page(html) as page:
        await page.locator(target).first.evaluate("e => { window.meant = e }")
        step = {
            "id": "elem_1",
            "description": "shopping cart link in the header",
            "action": "click",
        }
        service = Service(page, [step], index={7: target})
        result = await service.call(target, element_index=7, expected_text=text, **more)
        if not found(result):
            return None, await page.evaluate("hits")
        same = await page.locator(shipped(result)).evaluate("e => e === window.meant")
        return (shipped(result), same), await page.evaluate("hits")


@pytest.mark.parametrize("named", [None, "css=a.ico-cart"], ids=["words", "its-own-address"])
async def test_a_link_whose_words_stand_in_a_part_of_it(named):
    more = {"candidate_locator": named} if named else {}
    pick, hits = await _click(
        SHOP.format(LINK.format(LABEL), LINK.format("Shopping cart")),
        "a.ico-cart",
        "Shopping cart",
        **more,
    )
    assert pick == ('a:has-text("Shopping cart") >> nth=0', True)
    assert hits == ["Shopping cart (1)"]


@pytest.mark.parametrize(
    "inside",
    [
        "<span>Shopping cart</span> <button>(1)</button>",
        "<button>Shopping cart</button> <span>(1)</span>",
        "<span>Shopping cart</span> <i role=button tabindex=0>x</i>",
    ],
    ids=["another-button", "the-words-are-the-button", "a-cross"],
)
async def test_a_second_control_in_the_link_stays_refused(inside):
    box = "<div role=button tabindex=0 class='ico-cart'>{}</div>"
    html = SHOP.format(box.format(inside), box.format(inside))
    pick, hits = await _click(html, "div.ico-cart", "Shopping cart")
    assert (pick, hits) == (None, [])


CELL = "<li ROLE class='{0}' data-atomic={1}><b>{1}</b><abbr>{2}</abbr><em>{3}</em><data>{4}</data></li>"
TABLE = """
<style>li, aside {{ list-style: none; width: 95px; height: 82px; border: 1px solid; font: 12px/15px sans-serif; position: relative }}
 li > *, aside > * {{ display: block }} {css}</style>
<aside style="width:300px;height:160px"><h2>Hydrogen</h2><data>1.008</data></aside>
<ol>{cells}</ol>{more}
"""
THROUGH = "li > * { pointer-events: none }"  # the page's own: a cell is one target for the mouse


async def _weight(css=THROUGH, at="li:nth-child(1) data", more="", role="", **call):
    cell = CELL.replace("ROLE", role)
    cells = cell.format("Alkali", 1, "H", "Hydrogen", "1.008") + cell.format(
        "Noble", 2, "He", "Helium", "4.0026"
    )
    async with open_page(TABLE.format(css=css, cells=cells, more=more)) as page:
        step = {
            "id": "elem_1",
            "description": "weight of hydrogen in the table",
            "action": "get_text",
        }
        service = Service(page, [step], index={5: "li:nth-child(1)", 6: "li:nth-child(2)"})
        result = await service.call(at, expected_text="1.008", **call)
        if not found(result):
            return None
        return await page.locator(shipped(result)).evaluate(
            "e => (e.closest('li') || e.closest('aside') || e).localName + ' ' + e.textContent.trim()"
        ), shipped(result)


@pytest.mark.parametrize(
    "css",
    [THROUGH, ""],
    ids=["texts-hidden-from-the-pointer", "plain"],
)
async def test_the_text_under_the_exact_point(css):
    pick = await _weight(css)
    assert pick and pick[0] == "li 1.008"
    assert "1.008" not in pick[1]


async def test_a_cell_that_is_a_button():
    # its box is moved to its centre, off the text
    pick = await _weight("", role="role=button")
    assert pick and pick[0] == "li 1.008"


async def test_the_other_place_of_the_same_text():
    pick = await _weight(at="aside data")
    assert pick and pick[0] == "aside 1.008"


async def test_the_point_beside_the_text_stays_refused():
    # the cell alone does not say which "1.008" of the page is meant
    assert await _weight(at="li:nth-child(1) abbr") is None
    assert await _weight(at="li:nth-child(2) data") is None


@pytest.mark.parametrize(
    "more",
    [
        # what is drawn over the text took the point
        "<div style='position:fixed;inset:0;background:white'><p>Please wait</p></div>",
        "<div style='position:fixed;inset:0'><p>Please wait</p></div>",
    ],
    ids=["a-cover", "a-see-through-cover"],
)
async def test_a_text_under_a_cover_stays_refused(more):
    assert await _weight(more=more) is None


async def test_two_texts_under_one_point_stay_refused():
    twin = "<style>li { height: 82px } li data + data { margin-top: -15px }</style>"
    html = "<script>document.querySelector('li').insertAdjacentHTML('beforeend', '<data>1.008</data>')</script>"
    assert await _weight(more=twin + html) is None


async def test_a_text_nobody_sees_stays_refused():
    # the slides of a carousel lie on each other, all but one without colour
    assert await _weight(css=THROUGH + "li:first-child > data { opacity: 0 }") is None


async def test_the_exact_point_in_a_frame():
    cells = CELL.replace("ROLE", "").format("Alkali", 1, "H", "Hydrogen", "1.008")
    inner = TABLE.format(css=THROUGH, cells=cells, more="").replace('"', "'")
    html = f'<div style="height:70px">1.008</div><iframe id=table width=600 height=500 srcdoc="{inner}"></iframe>'
    async with open_page(html) as page:
        step = {
            "id": "elem_1",
            "description": "weight of hydrogen in the table",
            "action": "get_text",
        }
        frame = 'iframe[id="table"]'
        service = Service(page, [step], index={4: "iframe"})
        result = await service.call(f"{frame} >>> li data", expected_text="1.008")
        assert found(result), result.error
        inside = page.frame_locator(frame).locator(shipped(result).removeprefix(f"{frame} >>> "))
        assert await inside.evaluate("e => e.closest('li') && e.localName") == "data"


async def test_the_number_goes_first():
    # the agent's number names another cell: its point does not overrule it
    assert await _weight(element_index=6) is None

"""A loose ``text=`` of the model on a link or button we act on ships by the whole name, through the registered action.

``text=Reserve`` means "contains reserve". On the account page one link did; after the log out the plans page had two more
("Reserve room"), and the test's second click ended in a strict mode violation (31 Dec 2026, x04 twice).

    pytest tests/test_agent/test_whole_words_live.py -m fixture
"""

import pytest

from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

LINK = "<nav><a href='#a'>Home</a> <a href='#p' id=it>Reserve</a></nav>"
PLANS = "<p><a href='#1'>Reserve room</a></p><p><a href='#2'>Reserve room</a></p>"


async def _call(
    page,
    candidate,
    action="click",
    at="#it",
    text="Reserve",
    words="Reserve link in the header",
    **call,
):
    index = {1: "iframe", 7: at} if ">>>" in at else {7: at}
    step = {"id": "elem_1", "action": action, "description": words}
    call = {"element_index": 7, "expected_text": text, "candidate_locator": candidate, **call}
    result = await Service(page, [step, {"id": "elem_2"}], index).call(at, **call)
    assert found(result), result.extracted_content
    return shipped(result)


@pytest.mark.parametrize("candidate", ["text=Reserve", "text=reserve", "text= Reserve"])
async def test_the_link_is_found_on_the_next_page_too(candidate):
    async with open_page(LINK) as page:
        best = await _call(page, candidate)
        assert best == 'text="Reserve"'
        await page.set_content(PLANS + LINK)
        assert await page.locator("text=Reserve").count() == 3
        assert await page.locator(best).get_attribute("id") == "it"


@pytest.mark.parametrize(
    "later",
    [
        "<a href='#c' id=it>Cart <span class=badge>1</span></a><button>Add to cart</button>",
        "<a href='#c' id=it aria-label='Cart, 1 item'>Cart</a><button>Add to cart</button>",
    ],
)
async def test_the_cart_that_holds_something_on_the_next_page(later):
    async with open_page("<a href='#c' id=it>Cart</a>") as page:
        best = await _call(page, "text=Cart", text="Cart", words="Cart link in the header")
        await page.set_content(later)
        assert await page.locator(best).get_attribute("id") == "it"


@pytest.mark.parametrize(
    "html",
    [
        "<button id=it>Reserve</button>",
        "<div role=button id=it><i></i> Reserve\n</div>",
        "<input type=submit id=it value=Reserve>",
        "<a id=it onclick='x()'>Reserve</a>",  # no link for the browser
        # the words are drawn by a part of the link: its own exact text, not another element
        "<a href='#p'><span id=it>Reserve</span></a>",
        "<a href='#p' id=it style='text-transform:uppercase'>Reserve</a>",
    ],
)
async def test_each_kind_of_button(html):
    async with open_page(html) as page:
        assert await _call(page, "text=reserve") == 'text="Reserve"'


async def test_in_a_frame():
    async with open_page(f'<iframe id=f width=900 height=300 srcdoc="{LINK}"></iframe>') as page:
        await page.frame_locator("#f").locator("#it").wait_for()
        best = await _call(page, "text=Reserve", at="#f >>> #it")
        assert best.endswith('>>> text="Reserve"')


@pytest.mark.parametrize(
    "html, candidate, action",
    [
        # only a part of its words: the whole name may hold a number that changes
        ("<a href='#c' id=it>Reserve (2)</a>", "text=Reserve", "click"),
        # exact already
        (LINK, 'text="Reserve"', "click"),
        (LINK, "text='Reserve'", "click"),
        # other kinds of addresses are not touched
        (LINK, "a:has-text('Reserve')", "click"),
        (LINK, "nav >> text=Reserve", "click"),
        (LINK, "text=/^Reserve$/", "click"),
        (LINK, "id=it", "click"),
        # neither a link nor a button
        ("<label id=it>Reserve <input type=checkbox></label>", "text=Reserve", "click"),
        ("<div id=it onclick='x()'>Reserve</div>", "text=Reserve", "click"),
    ],
)
async def test_everything_else_ships_as_sent(html, candidate, action):
    async with open_page(html) as page:
        assert await _call(page, candidate, action) == candidate


async def test_a_read_is_not_touched():
    """A read has its own rules: a value never names its own element."""
    async with open_page(LINK) as page:
        words = "the text of the link in the header"
        assert 'text="Reserve"' != await _call(page, "text=Reserve", "get_text", words=words)

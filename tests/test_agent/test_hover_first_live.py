"""A click on what the page shows only while the pointer is over its row (31 Dec 2026, x02 twice).

TodoMVC draws the delete cross with ``li:hover .destroy``. Our click waited 5 seconds, a script click took its place, the
item was gone and nobody was told; the test, which has only the ``Click``, waited 30 seconds and turned red. Now the
pointer goes over the nearest block that is shown first, and the answer says so: ``hover_first``.

    pytest tests/test_agent/test_hover_first_live.py -m fixture
"""

import pytest

from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

STYLE = """<style>*{margin:0;padding:0} body{padding:60px;font:16px sans-serif} li{list-style:none;width:600px}
.view{height:50px;position:relative} .destroy{display:none;position:absolute;right:10px;top:5px;width:40px;height:40px}
</style><script>let clicks = 0, real = 0; addEventListener('click', (e) => { clicks++; real += e.isTrusted; }, true);</script>"""
SHOWS = "<style>li:hover .destroy{display:block}</style>"
ITEM = "<li><div class=view><label>{0}</label><button class=destroy onclick=\"this.closest('li').remove()\"></button></div></li>"
LIST = "<main><ul>" + ITEM.format("Book flight") + ITEM.format("Water plants") + "</ul></main>"
CROSS = "xpath=//li[contains(., 'Water plants')]//button[@class='destroy']"
STEPS = [
    {
        "id": "elem_1",
        "action": "click",
        "description": "delete button for 'Water plants' in the list",
    },
    {"id": "elem_2", "action": "get_text", "description": "the list"},
]


async def _delete(page, at="li:nth-of-type(2)", candidate=CROSS, steps=STEPS, **call):
    """As in the run: a point on the right end of the row, no number."""
    box = await page.locator(at).bounding_box()
    point = (box["x"] + box["width"] - 30, box["y"] + box["height"] / 2)
    await page.mouse.move(5, 5)
    given = {"candidate_locator": candidate, "row_anchor_text": "Water plants", **call}
    result = await Service(page, steps).call(point, **given)
    assert found(result), result.extracted_content
    return result


async def _as_the_test(page, html, result):
    """The answer replayed on a fresh page, by real clicks only: the lines of the test."""
    await page.set_content(html)
    await page.mouse.move(5, 5)
    if block := result.metadata.get("hover_first"):
        await page.locator(block).hover(timeout=2000)
    await page.locator(shipped(result)).click(timeout=2000)


@pytest.mark.parametrize(
    "shows",
    [
        SHOWS,
        "<style>.view:hover .destroy{display:block}</style>",
        "<style>.destroy{display:block;visibility:hidden} li:hover .destroy{visibility:visible}</style>",
    ],
)
async def test_the_cross_is_clicked_under_the_pointer_and_the_answer_says_so(shows):
    html = STYLE + shows + LIST
    async with open_page(html) as page:
        result = await _delete(page)
        assert result.metadata["hover_first"] == CROSS + " >> xpath=ancestor::*[1]"
        assert await page.locator("main").inner_text() == "Book flight"
        assert await page.evaluate("[clicks, real]") == [1, 1]
        assert "click performed" in result.long_term_memory
        await _as_the_test(page, html, result)
        assert (await page.locator("main").inner_text()).strip() == "Book flight"


async def test_a_cross_that_a_script_puts_there():
    html = (
        STYLE
        + LIST
        + """<script>for (const l of document.querySelectorAll('li')) {
        l.onmouseenter = () => l.querySelector('button').style.display = 'block';
        l.onmouseleave = () => l.querySelector('button').style.display = 'none'; }</script>"""
    )
    async with open_page(html) as page:
        result = await _delete(page)
        assert result.metadata["hover_first"].startswith(CROSS)
        assert await page.evaluate("[clicks, real]") == [1, 1]


@pytest.mark.parametrize(
    "shows",
    [
        "",  # nothing shows it: a menu closed for good, a duplicate for small screens
        # the pointer opens something else, over the cross
        "<style>.tip{display:none;position:absolute;inset:0;background:#fff} li:hover .tip{display:block}</style>",
        # it closes when the pointer leaves the words
        "<style>label{display:inline-block;width:300px;height:50px} label:hover + .destroy{display:block}</style>",
    ],
)
async def test_as_before_when_the_pointer_does_not_show_it(shows):
    """The script click takes its place, once, and no hover is told that the test could not use."""
    async with open_page(
        STYLE + shows + LIST.replace("</div>", "<i class=tip>Hint</i></div>")
    ) as page:
        result = await _delete(page)
        assert "hover_first" not in result.metadata
        assert await page.evaluate("[clicks, real]") == [1, 0]
        if ".tip" in shows:  # the pointer went away again
            assert await page.locator(".tip:visible").count() == 0


async def test_a_visible_button_gets_no_hover():
    async with open_page(STYLE + "<style>.destroy{display:block}</style>" + LIST) as page:
        result = await _delete(page)
        assert "hover_first" not in result.metadata
        assert await page.evaluate("[clicks, real]") == [1, 1]


async def test_a_block_that_is_the_whole_page_is_not_hovered():
    """The middle of the page is no row: what shows there is luck."""
    html = STYLE + "<style>main:hover .destroy{display:block}</style>"
    html += "<main style='height:600px'><h1>Water plants</h1><button class=destroy onclick='this.remove()'>x</button></main>"
    async with open_page(html) as page:
        result = await _delete(
            page, "h1", "css=button.destroy", row_anchor_text=None, expected_text="x"
        )
        assert "hover_first" not in result.metadata


async def test_in_a_frame():
    inner = (STYLE + SHOWS + LIST).replace('"', "&quot;")
    html = f'<iframe id=f width=900 height=270 srcdoc="{inner}"></iframe>'  # its middle is the second row
    async with open_page(html) as page:
        await page.frame_locator("#f").locator("li").nth(1).wait_for()
        await page.mouse.move(5, 5)
        service = Service(page, STEPS, {1: "iframe"})
        result = await service.call("#f", candidate_locator=CROSS, row_anchor_text="Water plants")
        assert found(result), result.extracted_content
        block = result.metadata["hover_first"]
        assert block == shipped(result) + " >> xpath=ancestor::*[1]" and ">>>" in block
        assert await page.frame_locator("#f").locator("main").inner_text() == "Book flight"

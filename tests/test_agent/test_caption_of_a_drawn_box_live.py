"""A click on a drawn dropdown never ships the caption beside it: a label of nothing, a click on it opens nothing.

Referenced by: nothing. Depends on: tests/test_agent/page_service.py.
"""

import pytest

from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture, pytest.mark.asyncio]

STEP = [{"id": "elem_1", "action": "click", "description": "Job Title dropdown"}, {"id": "elem_2"}]


@pytest.mark.parametrize("by_number", [True, False])
async def test_the_caption_is_not_the_box(by_number):
    page_html = (
        "<div class='group'><div><label class='cap'>Job Title</label></div>"
        "<div><div class='box' tabindex='0' style='width:300px;height:40px'>"
        "<div class='text-input'>-- Select --</div><i class='arrow'>v</i></div></div></div>"
    )
    async with open_page(page_html) as page:
        service = Service(page, STEP, {4: ".box"})
        more = {"element_index": 4} if by_number else {}
        result = await service.call(".box", expected_text="Job Title", **more)
        if found(result):
            hit = await page.locator(shipped(result)).evaluate("e => !e.closest('label')")
            assert hit, shipped(result)


async def test_the_label_of_a_real_control_still_ships():
    async with open_page("<label for=c>I agree</label><input type=checkbox id=c>") as page:
        step = [{"id": "elem_1", "action": "click", "description": "I agree checkbox"}, STEP[1]]
        result = await Service(page, step, {4: "#c"}).call(
            "#c", element_index=4, expected_text="I agree"
        )
        assert found(result), result.error

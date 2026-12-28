"""An address the browser AI wrote as a list with css= before each one, through the registered action."""

import pytest

from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

PAGE = """<main><ul id=js-results class=finder-results><li>Renew your passport</li><li>Get a passport</li></ul>
<p class=note>Two results</p></main>"""
GIVEN = "css=.finder-results, css=[data-module='gem-track-click']"


async def test_what_ships_is_what_was_counted():
    """gov.uk, 28 Dec 2026: only the point and this list named the results; the test then had no address for them."""
    step = {"id": "elem_1", "action": "get_text", "description": "results", "locate_only": True}
    async with open_page(PAGE) as page:
        service = Service(page, [step], verdicts=["match"])
        result = await service.call(".finder-results", candidate_locator=GIVEN)
        assert found(result)
        assert shipped(result) == "css=.finder-results, [data-module='gem-track-click']"
        assert await page.locator(shipped(result)).count() == 1


async def test_a_list_of_addresses_for_a_group():
    elements = [{"id": "elem_1", "action": "get_text", "description": "results", "group": True}]
    async with open_page(PAGE) as page:
        result = await Service(page, elements).call(
            "li",
            candidate_locator="css=.finder-results > li, css=.row",
            expected_text="Renew your passport",
            is_collection=True,
        )
        assert found(result)
        assert shipped(result) == "css=.finder-results > li, .row"
        assert await page.locator(shipped(result)).count() == 2

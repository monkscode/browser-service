"""``shows``: the text a check expects helps the agent find the element, and nothing else (plan 2026-12-23, C5).

bs #31 stays: a read never ships a locator that holds the value it reads. The plan now carries that value on
the element, so this is tested with it: a locator by that text would make the check pass on any page that
shows it anywhere, and fail to find the element on the day the text is wrong.

    pytest tests/test_agent/test_shows_live.py -m fixture
"""

import pytest

from tests.test_agent.page_service import Service, found, open_page, shipped

pytestmark = [pytest.mark.integration, pytest.mark.fixture]

PAGE = """<style>*{margin:0} body{padding:40px} p,h3{height:30px;margin-bottom:20px}</style>
<h1>Upload</h1><div class="done"><h3 class="title">File Uploaded!</h3><p class="name">Apache-2.0</p></div>
<p>Apache-2.0 is a licence</p>"""
AREA = "the upload result area"
TITLE = {"id": "elem_1", "action": "get_text", "description": AREA, "shows": "File Uploaded!"}
NAME = {"id": "elem_2", "action": "get_text", "description": AREA, "shows": "Apache-2.0"}


@pytest.mark.parametrize("numbered", [True, False], ids=["number", "point"])
@pytest.mark.parametrize("candidate", [None, "text=Apache-2.0", "css=p:has-text('Apache-2.0')"])
async def test_the_expected_text_never_enters_the_locator(candidate, numbered):
    async with open_page(PAGE) as page:
        service = Service(page, [TITLE, NAME], index={5: ".name"} if numbered else {})
        number = {"element_index": 5} if numbered else {}
        result = await service.call(
            ".name", "elem_2", expected_text="Apache-2.0", candidate_locator=candidate, **number
        )
        assert found(result), result.extracted_content
        for entry in result.metadata["all_locators"]:
            assert "apache" not in entry["locator"].lower()
        assert await page.locator(shipped(result)).inner_text() == "Apache-2.0"


async def test_an_element_that_only_its_value_names_is_still_refused():
    """No address without the value: not found, as before, whatever the plan expects."""
    rows = "".join(f"<p>{name}</p>" for name in ("MIT", "Apache-2.0", "GPL"))
    async with open_page(f"<div>{rows}</div><div>{rows}</div>") as page:
        plain = {**NAME, "id": "elem_1"}
        plain.pop("shows")
        answers = []
        for spec in (plain, {**NAME, "id": "elem_1"}):
            result = await Service(page, [spec]).call(
                "p >> nth=1", expected_text="Apache-2.0", candidate_locator="text=Apache-2.0"
            )
            assert "apache" not in (shipped(result) or "").lower()
            answers.append((found(result), shipped(result), result.extracted_content))
        without_the_text, with_it = answers
        assert without_the_text == with_it


async def test_two_checks_of_one_description_ship_two_elements():
    async with open_page(PAGE) as page:
        service = Service(page, [TITLE, NAME], index={5: ".title", 6: ".name"})
        first = await service.call(
            ".title", "elem_1", element_index=5, expected_text="File Uploaded!"
        )
        assert first.long_term_memory.endswith(" · DONE · next: elem_2")
        second = await service.call(".name", "elem_2", element_index=6, expected_text="Apache-2.0")
        assert second.is_done and shipped(first) != shipped(second)
        assert await page.locator(shipped(first)).inner_text() == "File Uploaded!"
        assert await page.locator(shipped(second)).inner_text() == "Apache-2.0"

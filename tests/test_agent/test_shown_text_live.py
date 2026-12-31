"""What a checked element shows when it does not hold the planned text as it is (``shown_text``, ``shown_tail``), on real
Chromium: NLRF decides with it whether the test may ask for the text in parts.

    pytest tests/test_agent/test_shown_text_live.py -m integration
"""

import pytest

from browser_service.locators.hidden_value import SECRET_MARK
from tests.test_agent.page_service import Service, found, open_page

pytestmark = pytest.mark.integration

HOUND = "The Hound of the Baskervilles by Arthur Conan Doyle"
SECRET = "q7-secret-value-Z"


async def _shown(html, shows, at="#it", rows=None, secrets=None):
    element = {"id": "elem_1", "action": "get_text", "description": "text", "shows": shows}
    async with open_page(html) as page:
        service = Service(page, [{**element, "group": rows is not None}], secrets=secrets)
        frame, _, address = at.rpartition(" >>> ")
        service.index = {5: at, **({6: frame} if frame else {})}
        sent = {"is_collection": True, "expected_text": "Arthur"} if rows else {"element_index": 5}
        result = await service.call(at, candidate_locator=f"css={rows or address}", **sent)
        assert found(result), result
        data = result.metadata or {}
        return data.get("shown_text"), data.get("shown_tail")


async def test_a_text_on_two_lines_is_given():
    title = "<b style='display:block'>The Hound of the Baskervilles</b>"
    page = f"<a id=it href=#>{title}<span>Arthur Conan Doyle</span></a>"
    assert await _shown(page, HOUND) == ("The Hound of the Baskervilles\nArthur Conan Doyle", None)


@pytest.mark.parametrize("shows", ["Arthur Conan Doyle", "arthur  conan", "", None, 5])
async def test_nothing_is_given_when_the_element_holds_the_text_or_none_is_planned(shows):
    assert await _shown("<p id=it>Arthur Conan Doyle</p>", shows) == (None, None)


async def test_of_a_list_the_row_with_most_of_the_words_is_given():
    rows = "".join(
        f"<li class=row><div>{title}</div><div>{who}</div></li>"
        for title, who in (
            ("The Sign of the Four", "Arthur Conan Doyle"),
            ("The Hound of the Baskervilles", "Arthur Conan Doyle"),
            ("The Hound of Heaven", "Francis Thompson"),
        )
    )
    given = await _shown(f"<ul>{rows}</ul>", HOUND, at=".row", rows="li.row")
    assert given == ("The Hound of the Baskervilles\nArthur Conan Doyle", None)
    # a later row holds it as it is: the test needs nothing else
    first = "The Sign of the Four Arthur Conan Doyle"
    assert (await _shown(f"<ul>{rows}</ul>", first, at=".row", rows="li.row"))[0] is not None
    given = await _shown(f"<ul>{rows}<li class=row>{first}</ul>", first, at=".row", rows="li.row")
    assert given == (None, None)


NUMBER = (
    "<style>.low {{ vertical-align: sub }} sub.flat {{ vertical-align: baseline }}</style>"
    "<output id=it>{}</output>"
)


@pytest.mark.parametrize(
    "html, value, tail",
    [
        ("1101<sub>2</sub>", "1101", "2"),
        ("D<sub class=flat>16</sub>", "D", "16"),
        ("<b>1101</b><span class=low>2</span>", "1101", "2"),
        ("= 1101<sub>2</sub> (binary)", "1101", "2"),
        ("1101<sup>2</sup>", "1101", None),  # a power, a footnote, the cents of a price
        ("1101<span>2</span>", "1101", None),
        ("0<b>1101</b><sub>2</sub>", "1101", None),  # another number
        ("1101<sub>2</sub>5", "1101", None),
        ("11<sub>2</sub>01", "1101", None),
        ("1101<sub>n</sub>", "1101", None),
    ],
)
async def test_a_small_number_right_behind_the_value_is_named(html, value, tail):
    assert (await _shown(NUMBER.format(html), value))[1] == tail


async def test_a_text_inside_a_frame():
    page = '<iframe id=f srcdoc="<p id=it>Status<br>Active</p>"></iframe>'
    assert await _shown(page, "Status Active", at="#f >>> #it") == ("Status\nActive", None)


async def test_a_secret_a_marked_field_and_a_long_text_are_not_given():
    page = f"<p id=it>Key<br>{SECRET}</p>"
    assert await _shown(page, "Key 1") == (f"Key\n{SECRET}", None)
    assert await _shown(page, "Key 1", secrets={"KEY": SECRET}) == (None, None)
    marked = f"<div id=it>Key<br><span {SECRET_MARK}>12345</span> for the shop</div>"
    assert await _shown(marked, "Key shop") == (None, None)
    assert await _shown(f"<p id=it>Total<br>{'long ' * 250}</p>", "Total 5") == (None, None)


async def test_a_field_keeps_its_value_for_itself():
    assert await _shown("<textarea id=it>Total\n5</textarea>", "Total 5") == (None, None)

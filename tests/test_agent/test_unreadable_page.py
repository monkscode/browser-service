"""A page that cannot be read (it navigates, a frame goes away) proves nothing: each look of a read then gives its
safe answer, and the pick stays as it was.

    pytest tests/test_agent/test_unreadable_page.py
"""

from unittest.mock import MagicMock

from browser_service.agent.actions import _by_whole_name
from browser_service.agent.registration import _document_text, _shown_text, _shows_no_text
from browser_service.locators.read_target import _inside_source


def _gone():
    """A page on which every look fails."""
    gone = Exception("Frame was detached")
    return MagicMock(locator=MagicMock(side_effect=gone), get_by_text=MagicMock(side_effect=gone))


async def test_no_text_is_told():
    assert await _shown_text(_gone(), "#total", None, "$30", {}) == {}


async def test_the_page_before_a_click_is_unknown():
    assert await _document_text(_gone(), None) is None


async def test_unknown_is_not_empty():
    assert await _shows_no_text(_gone(), "#total", None) is False


async def test_a_link_keeps_its_address():
    assert await _by_whole_name(_gone(), "text=Reserve") == "text=Reserve"


async def test_nothing_inside_is_taken():
    assert await _inside_source(_gone(), "Total $30", object()) is None

"""Which page the finder works on: the tab the agent is on, by the tab's own id, never by its address.

The whole path on a real browser: test_live_new_tab.py.
"""

import logging
from types import SimpleNamespace

import pytest

from browser_service.agent.registration import _agent_page


class Page:
    def __init__(self, tab, url="https://shop.test/"):
        self.tab, self.url, self.asked, self.context = tab, url, 0, self

    async def new_cdp_session(self, page):
        self.asked += 1
        if self.tab is None:
            raise RuntimeError("Target closed")
        return self

    async def send(self, method):
        assert method == "Target.getTargetInfo"
        return {"targetInfo": {"targetId": self.tab}}

    async def detach(self):
        pass


def _browser(*pages):
    return SimpleNamespace(contexts=[SimpleNamespace(pages=list(pages))])


def _agent_on(tab, *tabs):
    targets = [SimpleNamespace(target_id=t, target_type="page") for t in tabs]
    manager = SimpleNamespace(get_all_page_targets=lambda: targets)
    return SimpleNamespace(agent_focus_target_id=tab, session_manager=manager)


async def test_one_tab_needs_no_browser_call():
    page, ids = Page("A"), {}
    assert await _agent_page(_agent_on("A", "A"), _browser(page), page, ids) is page
    assert page.asked == 0 and ids == {page: "A"}


async def test_two_tabs_with_one_address_and_each_is_asked_once():
    one, two, ids = Page("A"), Page("B"), {}
    browser = _browser(one, two)
    for tab, page in (("B", two), ("A", one), ("B", two)):
        assert await _agent_page(_agent_on(tab, "A", "B"), browser, one, ids) is page
    assert (one.asked, two.asked) == (1, 1)


async def test_a_closed_page_is_chosen_anew():
    closed, left = Page("B"), Page("A")
    assert await _agent_page(_agent_on("A", "A"), _browser(left), closed, {closed: "B"}) is left


@pytest.mark.parametrize(
    "bs",
    [
        _agent_on("C", "A", "B", "C"),  # a tab Playwright has not heard of yet
        _agent_on(None, "A", "B"),
        SimpleNamespace(),  # a session that knows nothing of its tabs
    ],
)
async def test_a_tab_that_cannot_be_told_keeps_the_page(bs, caplog):
    one, two = Page("A"), Page("B")
    with caplog.at_level(logging.INFO):
        assert await _agent_page(bs, _browser(one, two), one, {}) is one
    assert "(signal: agent-tab-not-told)" in caplog.text and "shop.test" not in caplog.text


async def test_one_page_seen_while_the_agent_is_on_another_tab_is_said(caplog):
    page = Page("A")
    with caplog.at_level(logging.INFO):
        assert await _agent_page(_agent_on("B", "A", "B"), _browser(page), page, {}) is page
    assert "(signal: agent-tab-not-told)" in caplog.text


async def test_not_told_and_the_page_is_gone_or_blank_the_newest_is_taken():
    one, two, blank = Page(None), Page(None), Page(None, "about:blank")
    for current in (Page("X"), blank, None):
        assert await _agent_page(_agent_on("C"), _browser(blank, one, two), current, {}) is two
    assert await _agent_page(_agent_on("C"), _browser(), None, {}) is None

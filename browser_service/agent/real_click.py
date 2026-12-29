"""A click of browser-use 0.13.7 on an element in a frame or a shadow root is a mouse click, as the test's is.

Before it clicks, browser-use asks ``document.elementFromPoint`` in the element's own document whether something
covers it. For an element in a frame it asks there with a point of the whole page, and for one in a shadow root it
gets the root's host: both read as covered, and it runs ``element.click()`` instead of the mouse. That gives no
focus, no mouse press and no user activation, so what opens on one of them (a calendar, a list, a new tab) stays shut.

``click_what_is_reachable`` asks once more when browser-use says covered: the browser itself names the node a click
at that point hits, through frames and shadow roots. An element something else really covers stays a script click.
It holds for our own click and typing events and for the agent's.

Referenced by: browser_service/tasks/workflow.py (before the browser session is made).
Depends on: browser/browser_use_link.py; browser-use's DefaultActionWatchdog._check_element_occlusion (private:
tests/test_agent/test_real_click.py goes red on a bump that changes it).
"""

import functools
import inspect
import logging

from browser_service.browser.browser_use_link import cdp_call

logger = logging.getLogger(__name__)

_INSTALLED = "_asks_the_browser"

# The node at the point may be gone when it is asked: a ::before is a new node each time its element is drawn anew, and
# a script may write an element's content again. Then the point is asked once more, this often at most.
_TRIES = 5

# ``this``: the node the click hits. Is it the element, something inside it, or the label that hands it the click?
# A label hands on no click on a link or a control inside it. null: the node is gone.
_HITS_JS = """function (el) {
    const hit = this.nodeType ? this : this.element;  // Chromium 161 gives a ::before as a CSSPseudoElement
    if (!hit?.isConnected) return null;
    const OWN = 'a[href], button, details, embed, iframe, input:not([type=hidden]), label, select, textarea, '
        + 'img[usemap], object[usemap], audio[controls], video[controls]';
    let taken = false;
    for (let n = hit; n; n = n.assignedSlot || n.parentNode || n.host) {
        if (n === el || (!taken && n.localName === 'label' && n.control === el)) return true;
        taken ||= n.nodeType === 1 && n.matches(OWN);
    }
    return false;
}"""


async def _reached(backend_node_id, x, y, cdp_session) -> bool | None:
    """True when a mouse click at ``x``, ``y`` of the session's page lands on the element; None when the page changed in
    between. Raises when it cannot be read."""
    view = (await cdp_call(cdp_session, "Page.getLayoutMetrics"))["cssLayoutViewport"]
    # getNodeForLocation takes whole pixels of the document, not of the window
    at = {"x": round(x + view["pageX"]), "y": round(y + view["pageY"])}
    hit = await cdp_call(cdp_session, "DOM.getNodeForLocation", at)
    node, element = [
        (await cdp_call(cdp_session, "DOM.resolveNode", {"backendNodeId": n}))["object"]
        for n in (hit["backendNodeId"], backend_node_id)
    ]
    answer = await cdp_call(
        cdp_session,
        "Runtime.callFunctionOn",
        {
            "objectId": node["objectId"],
            "functionDeclaration": _HITS_JS,
            "arguments": [{"objectId": element["objectId"]}],
            "returnByValue": True,
        },
    )
    return answer["result"].get("value")


def click_what_is_reachable() -> bool:
    """Make browser-use use the mouse on an element of a frame or a shadow root that nothing covers.

    Holds for the whole process; a second call changes nothing. False, with a warning, when browser-use is not the
    one this was written for: such an element then gets browser-use's script click.
    """
    try:
        from browser_use.browser.watchdogs.default_action_watchdog import DefaultActionWatchdog

        if getattr(DefaultActionWatchdog, _INSTALLED, False):
            return True
        covered = DefaultActionWatchdog._check_element_occlusion
        takes = list(inspect.signature(covered).parameters)
        if takes != ["self", "backend_node_id", "x", "y", "cdp_session"]:
            raise TypeError(f"its check takes {takes}")
    except Exception as e:
        logger.warning(
            "browser-use has changed, an element in a frame gets its script click, which opens no calendar "
            f"({type(e).__name__}: {e}) (signal: frame-click-by-script)"
        )
        return False

    @functools.wraps(covered)
    async def _check_element_occlusion(self, backend_node_id, x, y, cdp_session):
        if not await covered(self, backend_node_id, x, y, cdp_session):
            return False
        for _ in range(_TRIES):
            try:
                reached = await _reached(backend_node_id, x, y, cdp_session)
            except Exception as e:  # a node that is gone cannot be named either
                logger.debug(f"what lies over the element was not read ({type(e).__name__}: {e})")
                continue
            if reached is not None:
                return not reached
        return True

    DefaultActionWatchdog._check_element_occlusion = _check_element_occlusion  # type: ignore[method-assign]
    setattr(DefaultActionWatchdog, _INSTALLED, True)
    return True

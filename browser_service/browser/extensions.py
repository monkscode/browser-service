"""One run at a time unpacks browser-use's browser extensions (ad blocker, cookie banners).

browser-use 0.13.7 looks after them at every browser start: an extension without a manifest.json in its folder
is deleted and unpacked again, without a lock. Runs that start together on an empty folder (a fresh container)
delete each other's files, and what is missing stays missing: the folder then counts as unpacked.

Referenced by: browser_service/tasks/workflow.py (before the browser session is made).
Depends on: browser-use's BrowserProfile._ensure_default_extensions_downloaded
(tests/test_browser/test_extensions.py goes red on a bump that changes it).
"""

import functools
import logging
import threading

logger = logging.getLogger(__name__)

_UNPACK = "_ensure_default_extensions_downloaded"
# All runs are threads of one process. Re-entrant: two first runs may both wrap the method.
_LOCK = threading.RLock()
# browser-use downloads without a timeout: a stalled download must not hold up every other run, and a browser
# start is given up after 30 s.
_WAIT_S = 20.0


def unpack_extensions_one_at_a_time() -> None:
    """Put one lock around browser-use's unpacking, for the whole process; a second call changes nothing."""
    from browser_use.browser.profile import BrowserProfile

    unpack = getattr(BrowserProfile, _UNPACK, None)
    if unpack is None:
        logger.warning(
            "browser-use has changed, runs that start together may unpack its extensions at once "
            "(signal: extensions-unlocked)"
        )
        return
    if getattr(unpack, "_one_at_a_time", False):
        return

    @functools.wraps(unpack)
    def one_at_a_time(self):
        global _WAIT_S
        held = _LOCK.acquire(timeout=_WAIT_S)
        if not held:
            _WAIT_S = 0.0  # the download hangs: the runs after this one do not wait for it too
        try:
            return unpack(self)
        finally:
            if held:
                _LOCK.release()

    setattr(one_at_a_time, "_one_at_a_time", True)
    setattr(BrowserProfile, _UNPACK, one_at_a_time)
